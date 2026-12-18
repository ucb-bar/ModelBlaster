/* MBH_SDPA on HMX fp16 (bounded error). Per head, keys x queries orientation (S^T = K Q^T) so that the per-column
 * convert bias of HMX is per query:
 *   pass 1  T = HMX(K, Q^T) * scale (binary16 out) -> m_q = max over valid keys (binary16, close to the true max)
 *   pass 2  X = HMX(K, Q^T) * scale - m_q: the bias is added inside the accumulator before the one binary16 rounding
 *           (probe 15), so X carries the accumulator's ~2^-15 |s| error instead of binary16 scores' 2^-11 |s|
 *   HVX     e = exp(X) in fp32 (pad keys 0), sum per query in fp32, P = RN16(e / sum) written in place: the HMX output
 *           tile layout of X (keys as rows) is the weight layout HMX wants for P^T
 *   pass 3  O^T = HMX(V^T, P^T) (rows d, columns queries), unpacked and transposed to [S][D].
 * Layouts (REPORT 12.3): 32 x 32 binary16 tiles, element (r, c) at half (r/2)*64 + c*2 + r%2; activations (r = row,
 * c = k), weights (r = k, c = column), outputs. Restricted to 1/sqrt(D) exact in binary16 (D = 16, 64, 256), Sp <= 1024. */
#include <stdlib.h>
#include <math.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_hexp.h"             /* r4-clip: hexp_neg3, hsum2, wt32_blk (byte-identical replacements) */
static int g_r4old = 1;             /* r4-clip: the round-3 code paths (all kernels but mbh_attn16d; there sdpa ip[17] bit 5) */
static int g_r4z0, g_r4k0;          /* r4-clip: bit 6 = round-3 staging zeroing / DMA order, bit 7 = round-3 key centring */
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);

#define T16 2048u
static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }
static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
static inline HVX_Vector fsplat(float f) { int32_t i; memcpy(&i, &f, 4); return Q6_V_vsplat_R(i); }

static inline HVX_Vector vrecip(HVX_Vector d)
{
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), d);
    const HVX_Vector two = fsplat(2.0f);
    for (int i = 0; i < 3; i++) r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    return r;
}
static inline HVX_Vector vexp(HVX_Vector x)            /* e^x for x <= ~0.1 (pass-2 outputs), clamped below */
{
    x = Q6_Vsf_vmax_VsfVsf(x, fsplat(-87.3f));
    const HVX_Vector magic = fsplat(12582912.0f);
    HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, fsplat(1.44269504f)), magic);
    HVX_Vector n = Q6_Vw_vsub_VwVw(t, Q6_V_vsplat_R(0x4B400000));
    HVX_Vector nf = Q6_Vsf_vsub_VsfVsf(t, magic);
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(0.693145752f)));
    r = Q6_Vsf_vsub_VsfVsf(r, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(1.42860677e-06f)));
    HVX_Vector p = fsplat(1.0f / 5040.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 720.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 120.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 24.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 6.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    /* n in [-126, 1]: one scale step (2^n normal) */
    HVX_Vector s1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n, Q6_V_vsplat_R(127)), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, s1);
}

/* pipelined variant: fast e^x (shared with mbhtp_vmath.h; relative error < 3e-6) */
static inline HVX_Vector vexp_fast(HVX_Vector x)
{
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, fsplat(-87.3f)), fsplat(88.7f));
    const HVX_Vector magic = fsplat(12582912.0f);
    const HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, fsplat(1.44269504f)), magic);
    const HVX_Vector nf = Q6_Vsf_vsub_VsfVsf(t, magic);
    const HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(0.693147181f)));
    HVX_Vector p = fsplat(1.0f / 120.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 24.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 6.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    /* t's bit pattern is 0x4B400000 + n: 2^n = (bits + 127 - 0x4B400000) << 23, n in [-126, 128) */
    const HVX_Vector s = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(t, Q6_V_vsplat_R(127 - 0x4B400000)), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, s);
}
#define HS(b) Q6_Vh_vsplat_R(b)
static inline HVX_Vector hmul(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vmpy_VhfVhf(a, b); }
static inline HVX_Vector hadd(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vadd_VhfVhf(a, b); }
static inline HVX_Vector hsub(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vsub_VhfVhf(a, b); }
/* e^x for x <= ~0.2 (clamped at -17: e^-17 = 4e-8), subnormal results rounded through two binary16 scalings */
static inline HVX_Vector hexp_neg(HVX_Vector x)
{
    x = Q6_Vhf_vmax_VhfVhf(x, HS(0xCC40));                                  /* -17 */
    const HVX_Vector y = hadd(hmul(x, HS(0x3DC5)), hmul(x, HS(0x0D1E)));      /* x log2(e), split constant */
    const HVX_Vector t = hadd(y, HS(0x6600));                                /* 1536 + RN(y) */
    const HVX_Vector f = hsub(y, hsub(t, HS(0x6600)));                       /* y - n, in [-0.5, 0.5] */
    HVX_Vector p = HS(0x20ED);                                               /* 2^f, degree 4 */
    p = hadd(hmul(p, f), HS(0x2B1B));
    p = hadd(hmul(p, f), HS(0x33B0));
    p = hadd(hmul(p, f), HS(0x398C));
    p = hadd(hmul(p, f), HS(0x3C00));
    const HVX_Vector n = Q6_Vh_vsub_VhVh(t, HS(0x6600));                     /* n in [-25, 0] */
    const HVX_Vector n1 = Q6_Vh_vasr_VhR(n, 1), n2 = Q6_Vh_vsub_VhVh(n, n1);
    const HVX_Vector s1 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n1, HS(15)), 10), s2 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n2, HS(15)), 10);
    return hmul(hmul(p, s1), s2);
}
/* 64 x 64 binary16 transpose in place (six perfect-shuffle rounds, ping-pong) */
static inline void vtrans64(HVX_Vector *a, HVX_Vector *b)
{
    for (int round = 0; round < 6; round++) {
        HVX_Vector *s = (round & 1) ? b : a, *d = (round & 1) ? a : b;
        for (int i = 0; i < 32; i++) {
            HVX_VectorPair q = Q6_W_vshuff_VVR(s[i + 32], s[i], -2);
            d[2 * i] = Q6_V_lo_W(q);
            d[2 * i + 1] = Q6_V_hi_W(q);
        }
    }
}

typedef struct {
    /* staging (row-major, binary16) */
    uint16_t *Qs, *Ks, *Vs;                /* [Sp][Dp] */
    uint16_t *Qt, *Vt;                     /* [Dp][Sp] */
    uint16_t *Os, *Ot;                     /* [Sp][Dp], [Dp][Sp] */
    /* tiles */
    uint8_t *Ka, *Qw, *Va, *P, *Oa;        /* K act [nkt][kd], Q^T wt [nqt][kd], V^T act [dt][nkt], P wt [nqt][nkt], O^T [dt][nqt] */
    HVX_Vector *tb;                        /* transpose buffers, 128 vectors per worker */
    float *E;                              /* fp32 exp per worker: [nkt*16 pairs][2][32] */
    int S, Sp, Dp, nkt, kd, ndt;
    atomic_int next;
    int phase;
    atomic_int ready;                      /* pipelined variant: query tiles whose pass 2 is done */
    uint8_t *B3s;                          /* pipelined variant: pass-3 bias blocks per query tile {1/sum_q, 0} */
    atomic_int ready1;                     /* pipelined variant: query tiles whose pass 1 is done */
    uint8_t *B2s;                          /* pipelined variant: pass-2 bias blocks per query tile {scale, -m_q} */
    atomic_int maxdone[32];
    uint16_t hscale;
    int hexp;                              /* pipelined variant: binary16 exp (ip[13] == 0) */
    const uint8_t *Mt;                     /* mbh_attn16: additive mask in the P tile layout (VTCM) or NULL */
} at_ctx;

/* transpose [R][C] -> [C][R] (R, C multiples of 64), blocks over workers */
typedef struct { const uint16_t *src; uint16_t *dst; int R, C; HVX_Vector *tb; atomic_int next; } tr_ctx;
static void tr_task(void *vc, int w, int nw)
{
    (void)nw;
    tr_ctx *t = vc;
    HVX_Vector *a = t->tb + (size_t)w * 128, *b = a + 64;
    const int nbr = t->R / 64, nbc = t->C / 64;
    for (;;) {
        const int k = atomic_fetch_add(&t->next, 1);
        if (k >= nbr * nbc) break;
        const int br = k / nbc, bc = k % nbc;
        for (int i = 0; i < 64; i++) a[i] = vld(t->src + (size_t)(br * 64 + i) * t->C + bc * 64);
        vtrans64(a, b);
        for (int i = 0; i < 64; i++) vst(t->dst + (size_t)(bc * 64 + i) * t->R + br * 64, a[i]);
    }
}
static void transpose(const uint16_t *src, uint16_t *dst, int R, int C, HVX_Vector *tb)
{
    tr_ctx t = {src, dst, R, C, tb};
    atomic_store(&t.next, 0);
    mbh_parallel(tr_task, &t, mbh_nworkers());
}

/* pack row pairs of a row-major [R][C] binary16 matrix into tiles: element (r, c) -> tile (r/32, c/32) at
 * (r%32/2)*64 + (c%32)*2 + r%2. Tile index = tidx(r/32, c/32). One vshuff per row pair and 64 columns. */
typedef struct { const uint16_t *src; uint8_t *dst; int R, C, mode, a, b; atomic_int next; } pk_ctx;
static inline size_t tile_at(const pk_ctx *p, int rt, int ct)
{
    /* mode 0: dst[(rt * a + ct)], mode 1: dst[(ct * a + rt)] (column-tile major, for weights) */
    return (p->mode ? (size_t)ct * p->a + rt : (size_t)rt * p->a + ct) * T16;
}
static void pk_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pk_ctx *p = vc;
    const int npair = p->R / 2, nseg = p->C / 64;
    for (;;) {
        const int k = atomic_fetch_add(&p->next, 8);
        if (k >= npair) break;
        const int ke = k + 8 < npair ? k + 8 : npair;
        for (int pr = k; pr < ke; pr++) {
            const uint16_t *r0 = p->src + (size_t)(2 * pr) * p->C, *r1 = r0 + p->C;
            const int rt = pr / 16, off = (pr % 16) * 128;
            for (int s = 0; s < nseg; s++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(vld(r1 + 64 * s), vld(r0 + 64 * s), -2);
                vst(p->dst + tile_at(p, rt, 2 * s) + off, Q6_V_lo_W(q));
                vst(p->dst + tile_at(p, rt, 2 * s + 1) + off, Q6_V_hi_W(q));
            }
        }
    }
}
static void pack(const uint16_t *src, uint8_t *dst, int R, int C, int mode, int a)
{
    pk_ctx p = {src, dst, R, C, mode, a, 0};
    atomic_store(&p.next, 0);
    mbh_parallel(pk_task, &p, mbh_nworkers());
}

static inline void hmx_bias(const void *b) { __asm__ volatile("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)b) : "memory"); }
/* one output tile: n k-tiles of activation A and weight W (contiguous), deep loads of up to 32 tiles */
static inline void hmx_tile(const uint8_t *A, const uint8_t *W, int n, uint8_t *O)
{
    MBH_HMX_CLRHF();
    for (int k = 0; k < n; k += 32) {
        const int m = n - k < 32 ? n - k : 32;
        const uint32_t rng = 2048u * (uint32_t)m - 1;
        __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(rng),
                         "r"(A + (size_t)k * T16), "r"(W + (size_t)k * T16) : "memory");
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
}

/* softmax of one query column tile cq, in place on P tiles (cq * nkt + rk) */
static void sm_task(void *vc, int w, int nw)
{
    (void)nw;
    at_ctx *c = vc;
    float *E = c->E + (size_t)w * c->nkt * 16 * 64;
    const int nqt = c->Sp / 32, S = c->S, nkt = c->nkt;
    const int npv = (S + 1) / 2;               /* valid key pairs */
    const HVX_VectorPred oddok = Q6_Q_vsetq_R(0);   /* placeholder */
    (void)oddok;
    for (;;) {
        const int cq = atomic_fetch_add(&c->next, 1);
        if (cq >= nqt) break;
        uint8_t *Pc = c->P + (size_t)cq * nkt * T16;
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), s2 = s0, s3 = s0;
        int p = 0;
        for (; p + 2 <= npv; p += 2) {         /* two pairs = four independent exp chains */
            const HVX_Vector x0 = vld(Pc + (size_t)(p / 16) * T16 + (p % 16) * 128);
            const HVX_Vector x1 = vld(Pc + (size_t)((p + 1) / 16) * T16 + ((p + 1) % 16) * 128);
            const HVX_VectorPair wa = Q6_Wsf_vcvt_Vhf(x0), wb = Q6_Wsf_vcvt_Vhf(x1);
            const HVX_Vector e0 = vexp(Q6_V_lo_W(wa)), e2 = vexp(Q6_V_lo_W(wb));
            const HVX_Vector e1 = vexp(Q6_V_hi_W(wa));
            HVX_Vector e3 = vexp(Q6_V_hi_W(wb));
            if (2 * (p + 1) + 1 >= S) e3 = Q6_V_vzero();
            vst(E + (size_t)p * 64, e0);
            vst(E + (size_t)p * 64 + 32, e1);
            vst(E + (size_t)p * 64 + 64, e2);
            vst(E + (size_t)p * 64 + 96, e3);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, e0);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, e1);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, e2);
            s3 = Q6_Vsf_vadd_VsfVsf(s3, e3);
        }
        for (; p < npv; p++) {
            const HVX_Vector x = vld(Pc + (size_t)(p / 16) * T16 + (p % 16) * 128);
            const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(x);         /* lo: even halves = key 2p, hi: key 2p + 1 */
            const HVX_Vector e0 = vexp(Q6_V_lo_W(w2));
            HVX_Vector e1 = vexp(Q6_V_hi_W(w2));
            if (2 * p + 1 >= S) e1 = Q6_V_vzero();
            vst(E + (size_t)p * 64, e0);
            vst(E + (size_t)p * 64 + 32, e1);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, e0);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, e1);
        }
        s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s2), Q6_Vsf_vadd_VsfVsf(s1, s3));
        s1 = Q6_V_vzero();
        const HVX_Vector inv = vrecip(Q6_Vsf_vadd_VsfVsf(s0, s1));
        for (int p = 0; p < npv; p++) {
            const HVX_Vector e0 = Q6_Vsf_vmpy_VsfVsf(vld(E + (size_t)p * 64), inv), e1 = Q6_Vsf_vmpy_VsfVsf(vld(E + (size_t)p * 64 + 32), inv);
            vst(Pc + (size_t)(p / 16) * T16 + (p % 16) * 128, Q6_Vhf_vcvt_VsfVsf(e0, e1));   /* out[2j] = e0[j], out[2j+1] = e1[j] */
        }
        for (int p = npv; p < nkt * 16; p++) vst(Pc + (size_t)(p / 16) * T16 + (p % 16) * 128, Q6_V_vzero());
    }
}

/* pipelined variant (ip[12] = 1): a worker takes query tile cq once the executor's HMX pass 2 has produced it, writes
 * E = exp(X) (binary16, unnormalised, in place) and the pass-3 convert scale 1/sum_q per query (the normalisation moves
 * into the HMX output convert of P V: per-column scale, binary16) */
static void sm2_one(at_ctx *c, int cq)
{
    const int S = c->S, nkt = c->nkt;
    const int npv = (S + 1) / 2;
    while (atomic_load(&c->ready) <= cq) { MBH_SPIN(); }
    uint8_t *Pc = c->P + (size_t)cq * nkt * T16;
    const uint8_t *Mq = c->Mt ? c->Mt + (size_t)cq * nkt * T16 : NULL;
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), s2 = s0, s3 = s0;
    const HVX_Vector evenmask = Q6_V_vsplat_R(0x0000ffff);
    int p = 0;
    if (c->hexp && !g_r4old && !Mq) {            /* r4-clip: the same values with hexp_neg3 and hsum2 (probe 40); the next
                                                  * four score vectors loaded one step ahead (P tiles are contiguous:
                                                  * vector p at p * 128) */
        HVX_Vector x0 = vld(Pc), x1 = vld(Pc + 128), x2 = vld(Pc + 256), x3 = vld(Pc + 384);
        for (; p + 4 <= npv; p += 4) {
            uint8_t *a0 = Pc + (size_t)p * 128;
            const uint8_t *nx = p + 8 <= 16 * nkt ? a0 + 512 : a0;      /* stays inside the query tile's P block */
            const HVX_Vector n0 = *(volatile const HVX_Vector *)nx, n1 = *(volatile const HVX_Vector *)(nx + 128),
                             n2 = *(volatile const HVX_Vector *)(nx + 256), n3 = *(volatile const HVX_Vector *)(nx + 384);
            const HVX_Vector e0 = hexp_neg3(x0), e1 = hexp_neg3(x1), e2 = hexp_neg3(x2);
            HVX_Vector e3 = hexp_neg3(x3);
            if (2 * (p + 3) + 1 >= S) e3 = Q6_V_vand_VV(e3, evenmask);
            vst(a0, e0); vst(a0 + 128, e1); vst(a0 + 256, e2); vst(a0 + 384, e3);
            const HVX_VectorPair w02 = hsum2(e0, e2), w13 = hsum2(e1, e3);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w02));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w02));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_V_lo_W(w13));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_V_hi_W(w13));
            x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        }
        for (; p < npv; p++) {
            uint8_t *a0 = Pc + (size_t)p * 128;
            HVX_Vector e0 = hexp_neg3(vld(a0));
            if (2 * p + 1 >= S) e0 = Q6_V_vand_VV(e0, evenmask);
            vst(a0, e0);
            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w0));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w0));
        }
    } else if (c->hexp && !g_r4old) {            /* r4-clip, with a mask: the same values with hexp_neg3 and hsum2 */
        for (; p + 4 <= npv; p += 4) {
            uint8_t *a0 = Pc + (size_t)(p >> 4) * T16 + (p & 15) * 128;
            HVX_Vector x0 = vld(a0), x1 = vld(a0 + 128), x2 = vld(a0 + 256), x3 = vld(a0 + 384);
            if (Mq) {
                const uint8_t *m = Mq + (size_t)p * 128;
                x0 = hadd(x0, vld(m)); x1 = hadd(x1, vld(m + 128)); x2 = hadd(x2, vld(m + 256)); x3 = hadd(x3, vld(m + 384));
            }
            const HVX_Vector e0 = hexp_neg3(x0), e1 = hexp_neg3(x1), e2 = hexp_neg3(x2);
            HVX_Vector e3 = hexp_neg3(x3);
            if (2 * (p + 3) + 1 >= S) e3 = Q6_V_vand_VV(e3, evenmask);
            vst(a0, e0); vst(a0 + 128, e1); vst(a0 + 256, e2); vst(a0 + 384, e3);
            const HVX_VectorPair w02 = hsum2(e0, e2), w13 = hsum2(e1, e3);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w02));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w02));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_V_lo_W(w13));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_V_hi_W(w13));
        }
        for (; p < npv; p++) {
            uint8_t *a0 = Pc + (size_t)(p / 16) * T16 + (p % 16) * 128;
            HVX_Vector e0 = hexp_neg3(Mq ? hadd(vld(a0), vld(Mq + (size_t)p * 128)) : vld(a0));
            if (2 * p + 1 >= S) e0 = Q6_V_vand_VV(e0, evenmask);
            vst(a0, e0);
            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w0));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w0));
        }
    } else if (c->hexp) {                        /* binary16 exp (64 lanes per op), fp32 sums; four chains per step */
        for (; p + 4 <= npv; p += 4) {
            /* p is a multiple of 4: the four vectors are in one tile, 128 bytes apart */
            uint8_t *a0 = Pc + (size_t)(p >> 4) * T16 + (p & 15) * 128;
            HVX_Vector x0 = vld(a0), x1 = vld(a0 + 128), x2 = vld(a0 + 256), x3 = vld(a0 + 384);
            if (Mq) {
                const uint8_t *m = Mq + (size_t)p * 128;
                x0 = hadd(x0, vld(m)); x1 = hadd(x1, vld(m + 128)); x2 = hadd(x2, vld(m + 256)); x3 = hadd(x3, vld(m + 384));
            }
            const HVX_Vector e0 = hexp_neg(x0), e1 = hexp_neg(x1), e2 = hexp_neg(x2);
            HVX_Vector e3 = hexp_neg(x3);
            if (2 * (p + 3) + 1 >= S) e3 = Q6_V_vand_VV(e3, evenmask);
            vst(a0, e0); vst(a0 + 128, e1); vst(a0 + 256, e2); vst(a0 + 384, e3);
            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2)));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3)));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3)));
        }
        for (; p < npv; p++) {
            uint8_t *a0 = Pc + (size_t)(p / 16) * T16 + (p % 16) * 128;
            HVX_Vector e0 = hexp_neg(Mq ? hadd(vld(a0), vld(Mq + (size_t)p * 128)) : vld(a0));
            if (2 * p + 1 >= S) e0 = Q6_V_vand_VV(e0, evenmask);
            vst(a0, e0);
            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w0));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w0));
        }
    } else {
        for (; p + 2 <= npv; p += 2) {
            uint8_t *a0 = Pc + (size_t)(p / 16) * T16 + (p % 16) * 128, *a1 = Pc + (size_t)((p + 1) / 16) * T16 + ((p + 1) % 16) * 128;
            const HVX_VectorPair wa = Q6_Wsf_vcvt_Vhf(vld(a0)), wb = Q6_Wsf_vcvt_Vhf(vld(a1));
            const HVX_Vector e0 = vexp_fast(Q6_V_lo_W(wa)), e1 = vexp_fast(Q6_V_hi_W(wa)), e2 = vexp_fast(Q6_V_lo_W(wb));
            HVX_Vector e3 = vexp_fast(Q6_V_hi_W(wb));
            if (2 * (p + 1) + 1 >= S) e3 = Q6_V_vzero();
            vst(a0, Q6_Vhf_vcvt_VsfVsf(e0, e1));
            vst(a1, Q6_Vhf_vcvt_VsfVsf(e2, e3));
            s0 = Q6_Vsf_vadd_VsfVsf(s0, e0);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, e1);
            s2 = Q6_Vsf_vadd_VsfVsf(s2, e2);
            s3 = Q6_Vsf_vadd_VsfVsf(s3, e3);
        }
        for (; p < npv; p++) {
            uint8_t *a0 = Pc + (size_t)(p / 16) * T16 + (p % 16) * 128;
            const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(a0));
            const HVX_Vector e0 = vexp_fast(Q6_V_lo_W(w2));
            HVX_Vector e1 = vexp_fast(Q6_V_hi_W(w2));
            if (2 * p + 1 >= S) e1 = Q6_V_vzero();
            vst(a0, Q6_Vhf_vcvt_VsfVsf(e0, e1));
            s0 = Q6_Vsf_vadd_VsfVsf(s0, e0);
            s1 = Q6_Vsf_vadd_VsfVsf(s1, e1);
        }
    }
    for (int q = npv; q < nkt * 16; q++) vst(Pc + (size_t)(q / 16) * T16 + (q % 16) * 128, Q6_V_vzero());
    s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s2), Q6_Vsf_vadd_VsfVsf(s1, s3));
    const HVX_Vector inv = vrecip(s0);
    HVX_Vector *bb = (HVX_Vector *)(c->B3s + (size_t)cq * 256);
    bb[0] = Q6_Vhf_vcvt_VsfVsf(inv, Q6_V_vzero());          /* word q = {RN16(1/sum_q), 0} */
    bb[1] = Q6_V_vzero();
}

/* pipelined variant, phase A job: per-query maxima of the pass-1 scores of tile cq (in P) -> pass-2 bias block */
static void max_job(at_ctx *c, int cq)
{
    const int S = c->S, nkt = c->nkt, npv = (S + 1) / 2;
    while (atomic_load(&c->ready1) <= cq) { MBH_SPIN(); }
    const uint8_t *T = c->P + (size_t)cq * nkt * T16;
    const uint8_t *Mq = c->Mt ? c->Mt + (size_t)cq * nkt * T16 : NULL;     /* tile vector p at p * 128 */
    HVX_Vector m0 = Q6_V_vsplat_R(0xfc00fc00), m1 = m0;            /* -inf */
    int p = 0;
    if (Mq)                                    /* scores scaled in binary16 (pass-1 convert) + mask */
        for (; p + 2 <= npv - 1; p += 2) {
            m0 = Q6_Vhf_vmax_VhfVhf(m0, hadd(vld(T + (size_t)p * 128), vld(Mq + (size_t)p * 128)));
            m1 = Q6_Vhf_vmax_VhfVhf(m1, hadd(vld(T + (size_t)(p + 1) * 128), vld(Mq + (size_t)(p + 1) * 128)));
        }
    for (; p + 2 <= npv - 1; p += 2) {
        m0 = Q6_Vhf_vmax_VhfVhf(m0, vld(T + (size_t)(p / 16) * T16 + (p % 16) * 128));
        m1 = Q6_Vhf_vmax_VhfVhf(m1, vld(T + (size_t)((p + 1) / 16) * T16 + ((p + 1) % 16) * 128));
    }
    for (; p < npv; p++) {
        HVX_Vector x = vld(T + (size_t)(p / 16) * T16 + (p % 16) * 128);
        if (Mq) x = hadd(x, vld(Mq + (size_t)p * 128));
        if (2 * p + 1 >= S) x = Q6_V_vmux_QVV(Q6_Q_vand_VR(Q6_V_vsplat_R(0x0000ffff), -1), x, Q6_V_vsplat_R(0xfc00fc00));
        m0 = Q6_Vhf_vmax_VhfVhf(m0, x);
    }
    const HVX_Vector m = Q6_Vhf_vmax_VhfVhf(m0, m1);
    const HVX_VectorPair dm = Q6_W_vdeal_VVR(m, m, -2);
    const HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(dm), Q6_V_hi_W(dm));
    const HVX_Vector neg = Q6_V_vxor_VV(mx, Q6_V_vsplat_R(0x80008000));
    const HVX_VectorPair bw = Q6_W_vshuff_VVR(neg, Q6_V_vsplat_R((int32_t)(c->hscale | (uint32_t)c->hscale << 16)), -2);
    HVX_Vector *bb = (HVX_Vector *)(c->B2s + (size_t)cq * 256);
    bb[0] = Q6_V_lo_W(bw);
    bb[1] = Q6_V_vzero();
    atomic_store(&c->maxdone[cq], 1);
}
static void sm2_one(at_ctx *c, int cq);
/* jobs 0 .. nqt-1: maxima (phase A); nqt .. 2 nqt - 1: softmax tiles (phase B) */
static void sm3_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    at_ctx *c = vc;
    const int nqt = c->Sp / 32;
    for (;;) {
        const int j = atomic_fetch_add(&c->next, 1);
        if (j >= 2 * nqt) break;
        if (j < nqt) max_job(c, j);
        else sm2_one(c, j - nqt);
    }
}

/* O^T tiles (dt, cq) -> Ot [Dp][Sp] row-major: vdeal of tiles cq, cq + 1 gives rows d, d + 1 over 64 queries */
typedef struct { const uint8_t *Oa; uint16_t *Ot; int nqt, Sp; atomic_int next; int ndt; } up_ctx;
static void up_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    up_ctx *u = vc;
    const int ncp = u->nqt / 2, nrp = u->ndt * 16;
    for (;;) {
        const int rp = atomic_fetch_add(&u->next, 1);          /* one row pair, all column pairs (no division) */
        if (rp >= nrp) break;
        const int dt = rp >> 4, pr = rp & 15, row = dt * 32 + 2 * pr;
        const uint8_t *a = u->Oa + (size_t)dt * u->nqt * T16 + pr * 128;
        for (int cp = 0; cp < ncp; cp++, a += 2 * T16) {
            HVX_VectorPair d = Q6_W_vdeal_VVR(vld(a + T16), vld(a), -2);
            vst(u->Ot + (size_t)row * u->Sp + cp * 64, Q6_V_lo_W(d));
            vst(u->Ot + (size_t)(row + 1) * u->Sp + cp * 64, Q6_V_hi_W(d));
        }
    }
}

extern uint64_t g_lstat[24];
#define g_astat (g_lstat + 16)          /* 16 staging+pack, 17 HMX passes 1-2 + max, 18 softmax, 19 pass 3 + unpack + out */

static inline int getenv_kc(const mbh_op *op) { return op->ip[22] == 0; }

/* key centring: kmean = mean of the valid keys (fp32, lanes in the widened even | odd order); K'[j] = [RN16(k - kmean) |
 * RN16(k - kmean - RN16(k - kmean))] (s' = q . k' differs from s by the per-query constant q . kmean: softmax unchanged;
 * the second limb keeps the centred keys exact to 2^-22) */
typedef struct { const uint16_t *Ks; uint16_t *Kc; const float *mean; int S, Dp; atomic_int next; } kc_ctx;
static void kc_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    kc_ctx *c = vc;
    const int nseg = c->Dp / 64;
    for (;;) {
        const int j0 = atomic_fetch_add(&c->next, 16);
        if (j0 >= c->S) break;
        const int j1 = j0 + 16 < c->S ? j0 + 16 : c->S;
        for (int j = j0; j < j1; j++)
            for (int sg = 0; sg < nseg; sg++) {
                const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(c->Ks + (size_t)j * c->Dp + 64 * sg));
                const HVX_Vector e = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(w2), vld(c->mean + 64 * sg));
                const HVX_Vector o = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(w2), vld(c->mean + 64 * sg + 32));
                const HVX_Vector k1 = Q6_Vhf_vcvt_VsfVsf(e, o);                 /* back in column order */
                const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(k1);
                const HVX_Vector k2 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vsub_VsfVsf(e, Q6_V_lo_W(w1)), Q6_Vsf_vsub_VsfVsf(o, Q6_V_hi_W(w1)));
                vst(c->Kc + (size_t)j * 2 * c->Dp + 64 * sg, k1);
                vst(c->Kc + (size_t)j * 2 * c->Dp + c->Dp + 64 * sg, k2);
            }
    }
}

/* vq-ports C684: binary16 1/sqrt(D) when the op carries no scale (ip[11] = 0). The old default was 0.125 for D = 64 and
 * 0.25 for every other D, right only for D = 16 / 64: plain sdpa ops with D = 32 got a 1.41x too large score scale. */
static uint16_t attn_hscale(int D)
{
    switch (D) {
    case 16: return 0x3400;
    case 32: return 0x31A8;
    case 64: return 0x3000;
    case 128: return 0x2DA8;
    }
    const float f = 1.0f / sqrtf((float)D);               /* RN binary16 of a normal value in (2^-14, 1) */
    uint32_t u; memcpy(&u, &f, 4);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff, h = (uint32_t)e << 10 | (m >> 13);
    const uint32_t r = m & 0x1fff;
    if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

int mbh_sdpa_hmx(const mbh_op *op, uint8_t *base)
{
    const int BH = op->ip[0], S = op->ip[1], D = op->ip[2];
    const int Sp = (S + 63) & ~63, Dp = (D + 63) & ~63;
    if (Sp > 1024 || Dp > 128 || !(D == 16 || D == 64)) return AEE_EUNSUPPORTED;
    const int nkt = Sp / 32, nqt = Sp / 32, kd = Dp / 32, ndt = Dp / 32;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t mat = al((uint32_t)Sp * Dp * 2, 2048);
    uint16_t *Qs = (uint16_t *)(V + off); off += mat;
    uint16_t *Ks = (uint16_t *)(V + off); off += mat;
    uint16_t *Vs = (uint16_t *)(V + off); off += mat;
    uint16_t *Qt = (uint16_t *)(V + off); off += mat;
    uint16_t *Vt = (uint16_t *)(V + off); off += mat;
    uint16_t *Ot = (uint16_t *)(V + off); off += mat;
    uint16_t *Os = (uint16_t *)(V + off); off += mat;
    const int kc = getenv_kc(op) ? 2 * kd : kd;            /* centred keys as two binary16 limbs: k tiles doubled */
    uint16_t *Kc = (uint16_t *)(V + off); off += 2 * mat;     /* [Sp][2 Dp] */
    float *kmean = (float *)(V + off); off += 2048;               /* keeps the tiles 2048-aligned */
    uint8_t *Ka = V + off; off += (uint32_t)nkt * kc * T16;
    uint8_t *Qw = V + off; off += (uint32_t)nqt * kc * T16;
    uint8_t *Va = V + off; off += (uint32_t)ndt * nkt * T16;
    uint8_t *P = V + off; off += (uint32_t)nqt * nkt * T16;
    uint8_t *Oa = V + off; off += (uint32_t)ndt * nqt * T16;
    uint8_t *T = V + off; off += (uint32_t)nkt * T16;
    uint8_t *B1 = V + off; off += 256;
    uint8_t *B2 = V + off; off += 256;
    uint8_t *B3 = V + off; off += 256;
    const int pipe = op->ip[12] != 0 && mbh_nworkers() > 1 && Sp / 32 <= 32;
    uint8_t *B3s = V + off; off += (uint32_t)nqt * 256;
    uint8_t *B2s = V + off; off += (uint32_t)nqt * 256;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    float *E = (float *)(V + off); off += (uint32_t)nkt * 16 * 64 * 4 * MBH_MAXW;
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    uint64_t t0 = mbh_qt();
    /* zero the staging once: pad rows / columns stay zero (DMA writes S rows x D columns) */
    for (uint32_t i = 0; i < 3 * mat; i += 128) vst((uint8_t *)Qs + i, Q6_V_vzero());
    for (uint32_t i = 0; i < 2 * mat; i += 128) vst((uint8_t *)Kc + i, Q6_V_vzero());
    /* bias banks: pass 1 {scale, 0}, pass 3 {1, 0}; pass 2 per column tile */
    /* layout (fused bmm-softmax-bmm attention, htp_rt.c): ip[3..10] = row / head strides of q, k, v, y in elements
     * (0: dense [BH][S][D]), ip[11] = binary16 scale bits (0: 1/sqrt(D)) */
    const uint16_t hscale = op->ip[11] ? (uint16_t)op->ip[11] : attn_hscale(D);          /* 0.125 / 0.25 */
    const uint32_t qrs = op->ip[3] ? op->ip[3] : D, krs = op->ip[5] ? op->ip[5] : D, vrs = op->ip[7] ? op->ip[7] : D,
                   yrs = op->ip[9] ? op->ip[9] : D;
    const size_t qhs = op->ip[3] ? op->ip[4] : (size_t)S * D, khs = op->ip[5] ? op->ip[6] : (size_t)S * D,
                 vhs = op->ip[7] ? op->ip[8] : (size_t)S * D, yhs = op->ip[9] ? op->ip[10] : (size_t)S * D;
    for (int i = 0; i < 64; i++) {
        ((uint16_t *)B1)[i] = (i & 1) ? 0 : hscale;
        ((uint16_t *)B3)[i] = (i & 1) ? 0 : 0x3c00;
        ((uint16_t *)B2)[i] = 0;
        ((uint16_t *)B1)[64 + i] = ((uint16_t *)B3)[64 + i] = ((uint16_t *)B2)[64 + i] = 0;
    }
    at_ctx c = {Qs, Ks, Vs, Qt, Vt, Os, Ot, Ka, Qw, Va, P, Oa, tb, E, S, Sp, Dp, nkt, kd, ndt};
    c.B3s = B3s;
    c.B2s = B2s;
    c.hscale = hscale;
    c.hexp = op->ip[13] == 0;
    const int npv = (S + 1) / 2;
    for (int b = 0; b < BH; b++) {
        const size_t o = (size_t)b * S * D;
        t0 = mbh_qt();
        (void)o;
        mbh_dma_2d(Qs, q + b * qhs, (uint32_t)D * 2, (uint32_t)S, (uint32_t)Dp * 2, qrs * 2);
        mbh_dma_2d(Ks, k + b * khs, (uint32_t)D * 2, (uint32_t)S, (uint32_t)Dp * 2, krs * 2);
        mbh_dma_2d(Vs, v + b * vhs, (uint32_t)D * 2, (uint32_t)S, (uint32_t)Dp * 2, vrs * 2);
        mbh_dma_drain();
        transpose(Qs, Qt, Sp, Dp, tb);
        transpose(Vs, Vt, Sp, Dp, tb);
        if (kc != kd) {
            /* mean of the valid keys per d (executor: S x Dp/64 vectors) */
            for (int sg = 0; sg < Dp / 64; sg++) {
                HVX_Vector se = Q6_V_vzero(), so = Q6_V_vzero();
                for (int j = 0; j < S; j++) {
                    const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg));
                    se = Q6_Vsf_vadd_VsfVsf(se, Q6_V_lo_W(w2));
                    so = Q6_Vsf_vadd_VsfVsf(so, Q6_V_hi_W(w2));
                }
                const HVX_Vector invS = fsplat(1.0f / (float)S);
                vst(kmean + 64 * sg, Q6_Vsf_vmpy_VsfVsf(se, invS));
                vst(kmean + 64 * sg + 32, Q6_Vsf_vmpy_VsfVsf(so, invS));
            }
            kc_ctx kx = {Ks, Kc, kmean, S, Dp};
            atomic_store(&kx.next, 0);
            mbh_parallel(kc_task, &kx, mbh_nworkers());
            pack(Kc, Ka, Sp, 2 * Dp, 0, kc);           /* K' act: rows keys, k = [d | d]: tile (rk, kt) at rk*kc + kt */
            pack(Qt, Qw, Dp, Sp, 1, kc);               /* Q^T wt tiles (kdt < kd) at cq*kc + kdt, then duplicated */
            for (int cq = 0; cq < nqt; cq++)
                for (int t = 0; t < kd; t++) {
                    const HVX_Vector *s0 = (const HVX_Vector *)(Qw + ((size_t)cq * kc + t) * T16);
                    HVX_Vector *d0 = (HVX_Vector *)(Qw + ((size_t)cq * kc + kd + t) * T16);
                    for (int i = 0; i < 16; i++) d0[i] = s0[i];
                }
        } else {
            pack(Ks, Ka, Sp, Dp, 0, kd);        /* K act: rows keys, k = d: tile (rk, kdt) at rk*kd + kdt */
            pack(Qt, Qw, Dp, Sp, 1, kd);        /* Q^T wt: rows d (k), cols queries: tile (kdt, cq) at cq*kd + kdt */
        }
        pack(Vt, Va, Dp, Sp, 0, nkt);       /* V^T act: rows d, k = keys: tile (dt, rk) at dt*nkt + rk */
        uint64_t t1 = mbh_qt();
        g_astat[0] += t1 - t0;
        if (pipe) {
            /* executor: HMX pass 1 for every query tile (scores into P), then pass 2 per tile once a worker has its
             * maxima; workers: maxima (phase A jobs), then exp / sums per tile as pass 2 produces it (phase B jobs) */
            atomic_store(&c.ready, 0);
            atomic_store(&c.ready1, 0);
            atomic_store(&c.next, 0);
            for (int q2 = 0; q2 < nqt; q2++) atomic_store(&c.maxdone[q2], 0);
            mbh_launch(sm3_task, &c, mbh_nworkers());
            hmx_bias(B1);
            for (int cq = 0; cq < nqt; cq++) {
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&c.ready1, cq + 1);
            }
            for (int cq = 0; cq < nqt; cq++) {
                while (!atomic_load(&c.maxdone[cq])) { MBH_SPIN(); }
                hmx_bias(B2s + (size_t)cq * 256);
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&c.ready, cq + 1);
            }
        } else
        for (int cq = 0; cq < nqt; cq++) {
            hmx_bias(B1);
            for (int rk = 0; rk < nkt; rk++) hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, T + (size_t)rk * T16);
            MBH_SYNCHT();
            /* max over the valid keys of each query (pairs of keys interleaved in a vector) */
            HVX_Vector m = Q6_V_vsplat_R(0xfc00fc00);            /* -inf */
            for (int p = 0; p < npv; p++) {
                HVX_Vector x = vld(T + (size_t)(p / 16) * T16 + (p % 16) * 128);
                if (2 * p + 1 >= S) x = Q6_V_vmux_QVV(Q6_Q_vand_VR(Q6_V_vsplat_R(0x0000ffff), -1), x, Q6_V_vsplat_R(0xfc00fc00));
                m = Q6_Vhf_vmax_VhfVhf(m, x);
            }
            const HVX_VectorPair dm = Q6_W_vdeal_VVR(m, m, -2);
            const HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(dm), Q6_V_hi_W(dm));     /* halves 0..31: query maxima */
            const HVX_Vector neg = Q6_V_vxor_VV(mx, Q6_V_vsplat_R(0x80008000));
            const HVX_VectorPair bw = Q6_W_vshuff_VVR(neg, Q6_V_vsplat_R((int32_t)(hscale | (uint32_t)hscale << 16)), -2);
            vst(B2, Q6_V_lo_W(bw));                               /* word c = {scale, -m_c} */
            hmx_bias(B2);
            for (int rk = 0; rk < nkt; rk++)
                hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, P + ((size_t)cq * nkt + rk) * T16);
            MBH_SYNCHT();
        }
        uint64_t t2 = mbh_qt();
        g_astat[1] += t2 - t1;
        if (pipe) mbh_join(sm3_task, &c);
        else {
            atomic_store(&c.next, 0);
            mbh_parallel(sm_task, &c, mbh_nworkers());
        }
        uint64_t t3 = mbh_qt();
        g_astat[2] += t3 - t2;
        /* P V: one deep accumulation over the key tiles (per-key-tile partials summed in fp32 were measured: no gain) */
        if (pipe)
            for (int cq = 0; cq < nqt; cq++) {
                hmx_bias(B3s + (size_t)cq * 256);
                for (int dt = 0; dt < ndt; dt++) hmx_tile(Va + (size_t)dt * nkt * T16, P + (size_t)cq * nkt * T16, nkt, Oa + ((size_t)dt * nqt + cq) * T16);
            }
        else {
            hmx_bias(B3);
            for (int dt = 0; dt < ndt; dt++)
                for (int cq = 0; cq < nqt; cq++) hmx_tile(Va + (size_t)dt * nkt * T16, P + (size_t)cq * nkt * T16, nkt, Oa + ((size_t)dt * nqt + cq) * T16);
        }
        MBH_SYNCHT();
        up_ctx u = {Oa, Ot, nqt, Sp, 0, ndt};
        atomic_store(&u.next, 0);
        mbh_parallel(up_task, &u, mbh_nworkers());
        transpose(Ot, Os, Dp, Sp, tb);
        mbh_dma_wait(mbh_dma_2d(y + b * yhs, Os, (uint32_t)D * 2, (uint32_t)S, yrs * 2, (uint32_t)Dp * 2));
        g_astat[3] += mbh_qt() - t3;
    }
    return 0;
}

/* ======================= opt-in HMX fp16 GEMM for bmm_strided / matmul (bounded error) =======================
 * C = scale * A B, binary16 in and out, on HMX (15-bit round-to-odd accumulator, one binary16 rounding at the convert;
 * the reference accumulates in fp32 in k order: not byte-identical, so only with HTP_BMM_HMX=1). A rows are staged and
 * packed as activation tiles, B as weight tiles (transposed first when stored [N][K]), output tiles unpacked by vdeal.
 * Row blocks of MB rows keep the VTCM plan bounded. Returns AEE_EUNSUPPORTED when scale is not exact in binary16. */
typedef struct { const uint8_t *Ct; uint16_t *Cs; int nct, Np, nrp; atomic_int next; } cu_ctx;
static void cu_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    cu_ctx *u = vc;
    const int ncp = u->nct / 2;
    for (;;) {
        const int rp = atomic_fetch_add(&u->next, 1);          /* one row pair, all column pairs (no division) */
        if (rp >= u->nrp) break;
        const int rt = rp >> 4, pr = rp & 15;
        const uint8_t *a = u->Ct + (size_t)rt * u->nct * T16 + pr * 128;
        for (int cp = 0; cp < ncp; cp++, a += 2 * T16) {
            HVX_VectorPair d = Q6_W_vdeal_VVR(vld(a + T16), vld(a), -2);
            vst(u->Cs + (size_t)(2 * rp) * u->Np + cp * 64, Q6_V_lo_W(d));
            vst(u->Cs + (size_t)(2 * rp + 1) * u->Np + cp * 64, Q6_V_hi_W(d));
        }
    }
}
int mbh_gemm_hmx(const uint16_t *A, int lda, const uint16_t *B, int bsk, int bsn, uint16_t *C, int csm, int M, int K, int N, float scale)
{
    uint16_t hs;
    { _Float16 h = (_Float16)scale; if ((float)h != scale) return AEE_EUNSUPPORTED; memcpy(&hs, &h, 2); }
    const int Kp = (K + 63) & ~63, Np = (N + 63) & ~63, kt = Kp / 32, nct = Np / 32;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint16_t *Bs = (uint16_t *)(V + off); off += al((uint32_t)Kp * Np * 2, 2048);
    uint16_t *Bt = (uint16_t *)(V + off); off += al((uint32_t)Np * Kp * 2, 2048);
    uint8_t *Bw = V + off; off += (uint32_t)kt * nct * T16;
    uint8_t *Bias = V + off; off += 2048;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    const uint32_t rowb = (uint32_t)Kp * 2 * 2 + (uint32_t)Np * 2 * 2;
    if (off + 64 * rowb + 4096 > g_vtcm_size) return AEE_ENOMEMORY;
    int MB = (int)((g_vtcm_size - off - 4096) / rowb) & ~63;
    const int Mp = (M + 63) & ~63;
    if (MB > Mp) MB = Mp;
    if (MB > 2048) MB = 2048;
    uint16_t *As = (uint16_t *)(V + off); off += al((uint32_t)MB * Kp * 2, 2048);
    uint8_t *Aa = V + off; off += (uint32_t)MB * Kp * 2;
    uint8_t *Ct = V + off; off += (uint32_t)MB * Np * 2;
    uint16_t *Cs = (uint16_t *)(V + off); off += al((uint32_t)MB * Np * 2, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    for (int i = 0; i < 64; i++) ((uint16_t *)Bias)[i] = (i & 1) ? 0 : hs;
    for (int i = 64; i < 128; i++) ((uint16_t *)Bias)[i] = 0;
    /* B -> weight tiles (rows k, columns n) */
    for (uint32_t i = 0; i < (uint32_t)Kp * Np * 2; i += 128) vst((uint8_t *)Bs + i, Q6_V_vzero());
    if (bsn == 1) {
        mbh_dma_wait(mbh_dma_2d(Bs, B, (uint32_t)N * 2, (uint32_t)K, (uint32_t)Np * 2, (uint32_t)bsk * 2));
    } else {
        for (uint32_t i = 0; i < (uint32_t)Np * Kp * 2; i += 128) vst((uint8_t *)Bt + i, Q6_V_vzero());
        mbh_dma_wait(mbh_dma_2d(Bt, B, (uint32_t)K * 2, (uint32_t)N, (uint32_t)Kp * 2, (uint32_t)bsn * 2));
        transpose(Bt, Bs, Np, Kp, tb);
    }
    pack(Bs, Bw, Kp, Np, 1, kt);
    for (uint32_t i = 0; i < (uint32_t)MB * Kp * 2; i += 128) vst((uint8_t *)As + i, Q6_V_vzero());
    for (int m0 = 0; m0 < M; m0 += MB) {
        const int rows = M - m0 < MB ? M - m0 : MB, rp = (rows + 63) & ~63, nrt = rp / 32;
        mbh_dma_wait(mbh_dma_2d(As, A + (size_t)m0 * lda, (uint32_t)K * 2, (uint32_t)rows, (uint32_t)Kp * 2, (uint32_t)lda * 2));
        pack(As, Aa, rp, Kp, 0, kt);
        hmx_bias(Bias);
        for (int rt = 0; rt < nrt; rt++)
            for (int ct = 0; ct < nct; ct++) hmx_tile(Aa + (size_t)rt * kt * T16, Bw + (size_t)ct * kt * T16, kt, Ct + ((size_t)rt * nct + ct) * T16);
        MBH_SYNCHT();
        cu_ctx u = {Ct, Cs, nct, Np, rp / 2};
        atomic_store(&u.next, 0);
        mbh_parallel(cu_task, &u, mbh_nworkers());
        mbh_dma_wait(mbh_dma_2d(C + (size_t)m0 * csm, Cs, (uint32_t)N * 2, (uint32_t)rows, (uint32_t)csm * 2, (uint32_t)Np * 2));
    }
    return 0;
}

/* ======================= mbh_attn16: pipelined HMX fp16 attention, general shapes (opt-in fp16 HMX variant) ==========
 * softmax(scale q k^T + mask) v per head with Sq queries and Sk keys (GQA groups as Sq = group x queries), strided
 * q / k / v / y, an optional additive mask pre-built at prepare in the P tile layout (ip[15], at op->cs), the scale as
 * binary16 bits (ip[11]). Passes as in mbh_sdpa_hmx's pipelined variant: HMX pass 1 for all query tiles, maxima on the
 * workers, pass 2 per tile (bias -m_q), binary16 exp + fp32 sums on the workers, pass 3 with the 1/sum convert scale. */
int mbh_attn16(const mbh_op *op, uint8_t *base)
{
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int Sqp = (Sq + 63) & ~63, Skp = (Sk + 63) & ~63, Dp = (D + 63) & ~63;
    if (Sqp > 1024 || Skp > 1024 || Dp > 128 || mbh_nworkers() < 2) return AEE_EUNSUPPORTED;
    const int nkt = Skp / 32, nqt = Sqp / 32, kd = Dp / 32, ndt = Dp / 32;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t matq = al((uint32_t)Sqp * Dp * 2, 2048), matk = al((uint32_t)Skp * Dp * 2, 2048);
    uint16_t *Qs = (uint16_t *)(V + off); off += matq;
    uint16_t *Ks = (uint16_t *)(V + off); off += matk;
    uint16_t *Vs = (uint16_t *)(V + off); off += matk;
    uint16_t *Qt = (uint16_t *)(V + off); off += matq;
    uint16_t *Vt = (uint16_t *)(V + off); off += matk;
    uint16_t *Ot = (uint16_t *)(V + off); off += matq;
    uint16_t *Os = (uint16_t *)(V + off); off += matq;
    const int kc = getenv_kc(op) ? 2 * kd : kd;
    uint16_t *Kc = (uint16_t *)(V + off); off += 2 * matk;
    float *kmean = (float *)(V + off); off += 2048;
    uint8_t *Ka = V + off; off += (uint32_t)nkt * kc * T16;
    uint8_t *Qw = V + off; off += (uint32_t)nqt * kc * T16;
    uint8_t *Va = V + off; off += (uint32_t)ndt * nkt * T16;
    uint8_t *P = V + off; off += (uint32_t)nqt * nkt * T16;
    uint8_t *Oa = V + off; off += (uint32_t)ndt * nqt * T16;
    uint8_t *Mt = NULL;
    if (op->ip[15]) { Mt = V + off; off += (uint32_t)nqt * nkt * T16; }
    uint8_t *B1 = V + off; off += 256;
    uint8_t *B3s = V + off; off += (uint32_t)nqt * 256;
    uint8_t *B2s = V + off; off += (uint32_t)nqt * 256;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    if (off > g_vtcm_size || nqt > 32) return AEE_ENOMEMORY;
    uint64_t t0 = mbh_qt();
    for (uint32_t i = 0; i < matq + 2 * matk; i += 128) vst((uint8_t *)Qs + i, Q6_V_vzero());
    for (uint32_t i = 0; i < 2 * matk; i += 128) vst((uint8_t *)Kc + i, Q6_V_vzero());
    int last = -1;
    if (Mt) last = mbh_dma_1d(Mt, base + op->cs, (uint32_t)nqt * nkt * T16);
    const uint16_t hscale = op->ip[11] ? (uint16_t)op->ip[11] : attn_hscale(D);
    const uint32_t qrs = op->ip[3] ? op->ip[3] : D, krs = op->ip[5] ? op->ip[5] : D, vrs = op->ip[7] ? op->ip[7] : D,
                   yrs = op->ip[9] ? op->ip[9] : D;
    const size_t qhs = op->ip[3] ? op->ip[4] : (size_t)Sq * D, khs = op->ip[5] ? op->ip[6] : (size_t)Sk * D,
                 vhs = op->ip[7] ? op->ip[8] : (size_t)Sk * D, yhs = op->ip[9] ? op->ip[10] : (size_t)Sq * D;
    for (int i = 0; i < 64; i++) ((uint16_t *)B1)[i] = (i & 1) ? 0 : hscale;
    for (int i = 64; i < 128; i++) ((uint16_t *)B1)[i] = 0;
    mbh_dma_wait(last);
    at_ctx c = {Qs, Ks, Vs, Qt, Vt, Os, Ot, Ka, Qw, Va, P, Oa, tb, NULL, Sk, Skp, Dp, nkt, kd, ndt};
    c.Sp = Sqp;                                  /* nqt = Sp / 32 in the worker jobs */
    c.B3s = B3s;
    c.B2s = B2s;
    c.hscale = hscale;
    c.hexp = op->ip[13] == 0 || Mt != NULL;
    c.Mt = Mt;
    const int nw = mbh_nworkers();
    for (int b = 0; b < BH; b++) {
        t0 = mbh_qt();
        mbh_dma_2d(Qs, q + b * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2);
        mbh_dma_2d(Ks, k + b * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2);
        mbh_dma_2d(Vs, v + b * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2);
        mbh_dma_drain();
        transpose(Qs, Qt, Sqp, Dp, tb);
        transpose(Vs, Vt, Skp, Dp, tb);
        if (kc != kd) {
            for (int sg = 0; sg < Dp / 64; sg++) {
                HVX_Vector se = Q6_V_vzero(), so = Q6_V_vzero();
                for (int j = 0; j < Sk; j++) {
                    const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg));
                    se = Q6_Vsf_vadd_VsfVsf(se, Q6_V_lo_W(w2));
                    so = Q6_Vsf_vadd_VsfVsf(so, Q6_V_hi_W(w2));
                }
                const HVX_Vector invS = fsplat(1.0f / (float)Sk);
                vst(kmean + 64 * sg, Q6_Vsf_vmpy_VsfVsf(se, invS));
                vst(kmean + 64 * sg + 32, Q6_Vsf_vmpy_VsfVsf(so, invS));
            }
            kc_ctx kx = {Ks, Kc, kmean, Sk, Dp};
            atomic_store(&kx.next, 0);
            mbh_parallel(kc_task, &kx, nw);
            pack(Kc, Ka, Skp, 2 * Dp, 0, kc);
            pack(Qt, Qw, Dp, Sqp, 1, kc);
            for (int cq = 0; cq < nqt; cq++)
                for (int t = 0; t < kd; t++) {
                    const HVX_Vector *s0 = (const HVX_Vector *)(Qw + ((size_t)cq * kc + t) * T16);
                    HVX_Vector *d0 = (HVX_Vector *)(Qw + ((size_t)cq * kc + kd + t) * T16);
                    for (int i = 0; i < 16; i++) d0[i] = s0[i];
                }
        } else {
            pack(Ks, Ka, Skp, Dp, 0, kd);
            pack(Qt, Qw, Dp, Sqp, 1, kd);
        }
        pack(Vt, Va, Dp, Skp, 0, nkt);
        uint64_t t1 = mbh_qt();
        g_astat[0] += t1 - t0;
        atomic_store(&c.ready, 0);
        atomic_store(&c.ready1, 0);
        atomic_store(&c.next, 0);
        for (int q2 = 0; q2 < nqt; q2++) atomic_store(&c.maxdone[q2], 0);
        mbh_launch(sm3_task, &c, nw);
        hmx_bias(B1);
        for (int cq = 0; cq < nqt; cq++) {
            for (int rk = 0; rk < nkt; rk++)
                hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, P + ((size_t)cq * nkt + rk) * T16);
            MBH_SYNCHT();
            atomic_store(&c.ready1, cq + 1);
        }
        for (int cq = 0; cq < nqt; cq++) {
            while (!atomic_load(&c.maxdone[cq])) { MBH_SPIN(); }
            hmx_bias(B2s + (size_t)cq * 256);
            for (int rk = 0; rk < nkt; rk++)
                hmx_tile(Ka + (size_t)rk * kc * T16, Qw + (size_t)cq * kc * T16, kc, P + ((size_t)cq * nkt + rk) * T16);
            MBH_SYNCHT();
            atomic_store(&c.ready, cq + 1);
        }
        uint64_t t2 = mbh_qt();
        g_astat[1] += t2 - t1;
        mbh_join(sm3_task, &c);
        uint64_t t3 = mbh_qt();
        g_astat[2] += t3 - t2;
        for (int cq = 0; cq < nqt; cq++) {
            hmx_bias(B3s + (size_t)cq * 256);
            for (int dt = 0; dt < ndt; dt++) hmx_tile(Va + (size_t)dt * nkt * T16, P + (size_t)cq * nkt * T16, nkt, Oa + ((size_t)dt * nqt + cq) * T16);
        }
        MBH_SYNCHT();
        up_ctx u = {Oa, Ot, nqt, Sqp, 0, ndt};
        atomic_store(&u.next, 0);
        mbh_parallel(up_task, &u, nw);
        transpose(Ot, Os, Dp, Sqp, tb);
        mbh_dma_wait(mbh_dma_2d(y + b * yhs, Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2));
        g_astat[3] += mbh_qt() - t3;
    }
    return 0;
}

/* ======================= mbh_attn16b: mbh_attn16 with heads batched per group (fewer worker launches) ==============
 * Per group of G heads (as many as fit VTCM, G x query tiles <= 64): UDMA of every head's q / k / v, one worker
 * launch for the staging (transposes, key centring, packs; a head per job), HMX passes 1 and 2 over all heads with
 * the maxima / softmax jobs of all heads on the workers, pass 3 over all heads, one launch for unpack + transpose,
 * UDMA out. Same arithmetic as mbh_attn16. */
#define AB_MAXG 16
typedef struct {
    uint32_t Qs, Ks, Vs, Qt, Vt, Ot, Os, Kc, km, Ka, Qw, Va, P, Oa, B2s, B3s, size;
} ab_lay;
typedef struct {
    const ab_lay *L;
    uint8_t *hb[AB_MAXG];
    at_ctx *ac;
    int G, Sq, Sk, Sqp, Skp, Dp, kd, kc, nkt, nqt, ndt;
    HVX_Vector *tb;
    atomic_int next;
    int wt;                                /* htp-dav2 (ip[17] bit 1, Dp = 64): Q^T / V^T tiles by direct word transposes */
    uint32_t vaoff;                        /* htp-qnn252-tf (mbh_attn16c): second V^T tile buffer of odd groups */
} ab_ctx;
/* 32 rows of 64 binary16 (one vector each, row stride rs halves) -> the 32 x 32 transpose of their 32-bit words (five
 * perfect-shuffle rounds, as vtrans64): result vector p = d-pair p of the 32 rows = row pair p%16 of the HMX tile p/16
 * with the rows as columns. Writes the 32 result vectors to dst + (p / 16) * ts + (p % 16) * 128. Pure data movement:
 * the same tiles as transpose + pack. */
static inline void wt32_tiles(const uint16_t *src, int rs, HVX_Vector *a, HVX_Vector *b, uint8_t *dst, size_t ts)
{
    for (int i = 0; i < 32; i++) a[i] = vld(src + (size_t)i * rs);
    for (int round = 0; round < 5; round++) {
        HVX_Vector *s = (round & 1) ? b : a, *d = (round & 1) ? a : b;
        for (int i = 0; i < 16; i++) {
            HVX_VectorPair q = Q6_W_vshuff_VVR(s[i + 16], s[i], -4);
            d[2 * i] = Q6_V_lo_W(q);
            d[2 * i + 1] = Q6_V_hi_W(q);
        }
    }
    for (int p = 0; p < 32; p++) vst(dst + (size_t)(p >> 4) * ts + (p & 15) * 128, b[p]);
}
static void ab_prep_task(void *vc, int w, int nw)
{
    (void)nw;
    ab_ctx *a = vc;
    const ab_lay *L = a->L;
    for (;;) {
        const int h = atomic_fetch_add(&a->next, 1);
        if (h >= a->G) break;
        uint8_t *B = a->hb[h];
        uint16_t *Qs = (uint16_t *)(B + L->Qs), *Ks = (uint16_t *)(B + L->Ks), *Vs = (uint16_t *)(B + L->Vs);
        uint16_t *Qt = (uint16_t *)(B + L->Qt), *Vt = (uint16_t *)(B + L->Vt), *Kc = (uint16_t *)(B + L->Kc);
        float *kmean = (float *)(B + L->km);
        uint8_t *Ka = B + L->Ka, *Qw = B + L->Qw, *Va = B + L->Va + a->vaoff;
        const int Dp = a->Dp, kd = a->kd, kc = a->kc;
        uint64_t q0 = mbh_qt();
        if (a->wt) {                                       /* Q^T -> Qw [cq][kc] (first kd tiles), V^T -> Va [dt][nkt] */
            HVX_Vector *ta = a->tb + (size_t)w * 128, *tbb = ta + 64;
            for (int cq = 0; cq < a->nqt; cq++) wt32_tiles(Qs + (size_t)cq * 32 * Dp, Dp, ta, tbb, Qw + (size_t)cq * kc * T16, T16);
            for (int kt = 0; kt < a->nkt; kt++) wt32_tiles(Vs + (size_t)kt * 32 * Dp, Dp, ta, tbb, Va + (size_t)kt * T16, (size_t)a->nkt * T16);
        } else {
        tr_ctx t1 = {Qs, Qt, a->Sqp, Dp, a->tb};
        atomic_store(&t1.next, 0);
        tr_task(&t1, w, 1);
        tr_ctx t2 = {Vs, Vt, a->Skp, Dp, a->tb};
        atomic_store(&t2.next, 0);
        tr_task(&t2, w, 1);
        }
        uint64_t q1 = mbh_qt();
        g_lstat[20] += q1 - q0;
        if (kc != kd) {
            for (int sg = 0; sg < Dp / 64; sg++) {
                HVX_Vector se = Q6_V_vzero(), so = Q6_V_vzero();
                for (int j = 0; j < a->Sk; j++) {
                    const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg));
                    se = Q6_Vsf_vadd_VsfVsf(se, Q6_V_lo_W(w2));
                    so = Q6_Vsf_vadd_VsfVsf(so, Q6_V_hi_W(w2));
                }
                const HVX_Vector invS = fsplat(1.0f / (float)a->Sk);
                vst(kmean + 64 * sg, Q6_Vsf_vmpy_VsfVsf(se, invS));
                vst(kmean + 64 * sg + 32, Q6_Vsf_vmpy_VsfVsf(so, invS));
            }
            kc_ctx kx = {Ks, Kc, kmean, a->Sk, Dp};
            atomic_store(&kx.next, 0);
            kc_task(&kx, w, 1);
            g_lstat[21] += mbh_qt() - q1;
            pk_ctx p1 = {Kc, Ka, a->Skp, 2 * Dp, 0, kc, 0};
            atomic_store(&p1.next, 0);
            pk_task(&p1, w, 1);
            if (!a->wt) {
            pk_ctx p2 = {Qt, Qw, Dp, a->Sqp, 1, kc, 0};
            atomic_store(&p2.next, 0);
            pk_task(&p2, w, 1);
            }
            for (int cq = 0; cq < a->nqt; cq++)
                for (int t = 0; t < kd; t++) {
                    const HVX_Vector *s0 = (const HVX_Vector *)(Qw + ((size_t)cq * kc + t) * T16);
                    HVX_Vector *d0 = (HVX_Vector *)(Qw + ((size_t)cq * kc + kd + t) * T16);
                    for (int i = 0; i < 16; i++) d0[i] = s0[i];
                }
        } else {
            pk_ctx p1 = {Ks, Ka, a->Skp, Dp, 0, kd, 0};
            atomic_store(&p1.next, 0);
            pk_task(&p1, w, 1);
            if (!a->wt) {
            pk_ctx p2 = {Qt, Qw, Dp, a->Sqp, 1, kd, 0};
            atomic_store(&p2.next, 0);
            pk_task(&p2, w, 1);
            }
        }
        if (!a->wt) {
        pk_ctx p3 = {Vt, Va, Dp, a->Skp, 0, a->nkt, 0};
        atomic_store(&p3.next, 0);
        pk_task(&p3, w, 1);
        }
        g_lstat[22] += mbh_qt() - q1;
    }
}
static void ab_unpack_task(void *vc, int w, int nw)
{
    (void)nw;
    ab_ctx *a = vc;
    const ab_lay *L = a->L;
    if (a->wt) {                                         /* per (head, query tile): the 32 x 32 word transpose of the two
                                                          * O^T tiles' row pairs = 32 rows of Os (same bytes as unpack + transpose) */
        HVX_Vector *x = a->tb + (size_t)w * 128, *y = x + 64;
        const int nj = a->G * a->nqt;
        for (;;) {
            const int jb = atomic_fetch_add(&a->next, 1);
            if (jb >= nj) break;
            const int h = jb / a->nqt, cq = jb - h * a->nqt;
            uint8_t *B = a->hb[h];
            const uint8_t *O = B + L->Oa;
            for (int p = 0; p < 32; p++) x[p] = vld(O + ((size_t)(p >> 4) * a->nqt + cq) * T16 + (p & 15) * 128);
            for (int round = 0; round < 5; round++) {
                HVX_Vector *s = (round & 1) ? y : x, *d = (round & 1) ? x : y;
                for (int i = 0; i < 16; i++) {
                    HVX_VectorPair q = Q6_W_vshuff_VVR(s[i + 16], s[i], -4);
                    d[2 * i] = Q6_V_lo_W(q);
                    d[2 * i + 1] = Q6_V_hi_W(q);
                }
            }
            uint16_t *Os = (uint16_t *)(B + L->Os) + (size_t)cq * 32 * a->Dp;
            for (int i = 0; i < 32; i++) vst(Os + (size_t)i * a->Dp, y[i]);
        }
        return;
    }
    for (;;) {
        const int h = atomic_fetch_add(&a->next, 1);
        if (h >= a->G) break;
        uint8_t *B = a->hb[h];
        up_ctx u = {B + L->Oa, (uint16_t *)(B + L->Ot), a->nqt, a->Sqp, 0, a->ndt};
        atomic_store(&u.next, 0);
        up_task(&u, w, 1);
        tr_ctx t = {(uint16_t *)(B + L->Ot), (uint16_t *)(B + L->Os), a->Dp, a->Sqp, a->tb};
        atomic_store(&t.next, 0);
        tr_task(&t, w, 1);
    }
}
/* htp-qnn252-tf2 single-pass variant (ip[17] bit 3, mbh_attn16c only): pass 2 runs without the per-query bias (scale only),
 * so P holds RN16(scale s); the worker takes the per-query maximum m from those tiles (as max_job, + mask) and subtracts it
 * in binary16 in place, then sm2_one exponentiates. One HMX score pass instead of two; s - m is rounded twice (bounded
 * class; numerics differ from the two-pass kernel: opt-in). */
/* sm2_one's binary16-exp branch with x - m_q (binary16) taken inside the loop: the same values as subtracting in place first */
static void sm2_sp(at_ctx *c, int cq, HVX_Vector mv)
{
    const int S = c->S, nkt = c->nkt;
    const int npv = (S + 1) / 2;
    uint8_t *Pc = c->P + (size_t)cq * nkt * T16;
    const uint8_t *Mq = c->Mt ? c->Mt + (size_t)cq * nkt * T16 : NULL;
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), s2 = s0, s3 = s0;
    const HVX_Vector evenmask = Q6_V_vsplat_R(0x0000ffff);
    int p = 0;
    for (; p + 4 <= npv; p += 4) {
        uint8_t *a0 = Pc + (size_t)(p >> 4) * T16 + (p & 15) * 128;
        HVX_Vector x0 = hsub(vld(a0), mv), x1 = hsub(vld(a0 + 128), mv), x2 = hsub(vld(a0 + 256), mv), x3 = hsub(vld(a0 + 384), mv);
        if (Mq) {
            const uint8_t *m = Mq + (size_t)p * 128;
            x0 = hadd(x0, vld(m)); x1 = hadd(x1, vld(m + 128)); x2 = hadd(x2, vld(m + 256)); x3 = hadd(x3, vld(m + 384));
        }
        const HVX_Vector e0 = hexp_neg(x0), e1 = hexp_neg(x1), e2 = hexp_neg(x2);
        HVX_Vector e3 = hexp_neg(x3);
        if (2 * (p + 3) + 1 >= S) e3 = Q6_V_vand_VV(e3, evenmask);
        vst(a0, e0); vst(a0 + 128, e1); vst(a0 + 256, e2); vst(a0 + 384, e3);
        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2)));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3)));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3)));
    }
    for (; p < npv; p++) {
        uint8_t *a0 = Pc + (size_t)(p / 16) * T16 + (p % 16) * 128;
        const HVX_Vector x = hsub(vld(a0), mv);
        HVX_Vector e0 = hexp_neg(Mq ? hadd(x, vld(Mq + (size_t)p * 128)) : x);
        if (2 * p + 1 >= S) e0 = Q6_V_vand_VV(e0, evenmask);
        vst(a0, e0);
        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w0));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w0));
    }
    for (int q = npv; q < nkt * 16; q++) vst(Pc + (size_t)(q / 16) * T16 + (q % 16) * 128, Q6_V_vzero());
    s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s2), Q6_Vsf_vadd_VsfVsf(s1, s3));
    const HVX_Vector inv = vrecip(s0);
    HVX_Vector *bb = (HVX_Vector *)(c->B3s + (size_t)cq * 256);
    bb[0] = Q6_Vhf_vcvt_VsfVsf(inv, Q6_V_vzero());
    bb[1] = Q6_V_vzero();
}
static void sp_pre(at_ctx *c, int cq)
{
    const int S = c->S, nkt = c->nkt, npv = (S + 1) / 2;
    while (atomic_load(&c->ready) <= cq) { MBH_SPIN(); }
    uint8_t *T = c->P + (size_t)cq * nkt * T16;
    const uint8_t *Mq = c->Mt ? c->Mt + (size_t)cq * nkt * T16 : NULL;
    HVX_Vector m0 = Q6_V_vsplat_R(0xfc00fc00), m1 = m0;
    int p = 0;
    for (; p + 2 <= npv - 1; p += 2) {
        HVX_Vector x0 = vld(T + (size_t)(p / 16) * T16 + (p % 16) * 128), x1 = vld(T + (size_t)((p + 1) / 16) * T16 + ((p + 1) % 16) * 128);
        if (Mq) { x0 = hadd(x0, vld(Mq + (size_t)p * 128)); x1 = hadd(x1, vld(Mq + (size_t)(p + 1) * 128)); }
        m0 = Q6_Vhf_vmax_VhfVhf(m0, x0);
        m1 = Q6_Vhf_vmax_VhfVhf(m1, x1);
    }
    for (; p < npv; p++) {
        HVX_Vector x = vld(T + (size_t)(p / 16) * T16 + (p % 16) * 128);
        if (Mq) x = hadd(x, vld(Mq + (size_t)p * 128));
        if (2 * p + 1 >= S) x = Q6_V_vmux_QVV(Q6_Q_vand_VR(Q6_V_vsplat_R(0x0000ffff), -1), x, Q6_V_vsplat_R(0xfc00fc00));
        m0 = Q6_Vhf_vmax_VhfVhf(m0, x);
    }
    const HVX_Vector m = Q6_Vhf_vmax_VhfVhf(m0, m1);
    const HVX_VectorPair dm = Q6_W_vdeal_VVR(m, m, -2);
    const HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(dm), Q6_V_hi_W(dm));    /* lane q (< 32): max of query q */
    const HVX_Vector mv = Q6_V_lo_W(Q6_W_vshuff_VVR(mx, mx, -2));            /* halves (2q, 2q + 1) = m_q */
    if (c->hexp) { sm2_sp(c, cq, mv); return; }                             /* subtraction inside the exp loop */
    for (p = 0; p + 4 <= npv; p += 4) {                                     /* four vectors of one tile (p % 4 == 0) */
        uint8_t *a = T + (size_t)(p >> 4) * T16 + (p & 15) * 128;
        vst(a, hsub(vld(a), mv)); vst(a + 128, hsub(vld(a + 128), mv)); vst(a + 256, hsub(vld(a + 256), mv)); vst(a + 384, hsub(vld(a + 384), mv));
    }
    for (; p < npv; p++) { uint8_t *a = T + (size_t)(p / 16) * T16 + (p % 16) * 128; vst(a, hsub(vld(a), mv)); }
}
/* maxima / softmax jobs of all heads: job j < G nqt -> max of (h, cq), else softmax of (h, cq) */
typedef struct { at_ctx *ac; int G, nqt; uint8_t jh[128], jc[128]; atomic_int next; int sp; } sm4_ctx;
static void sm4_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    sm4_ctx *s = vc;
    const int nt = s->G * s->nqt;
    if (s->sp)                                                   /* single pass: one job per (head, query tile) */
        for (;;) {
            const int t = atomic_fetch_add(&s->next, 1);
            if (t >= nt) return;
            sp_pre(&s->ac[s->jh[t]], s->jc[t]);
            if (!s->ac[s->jh[t]].hexp) sm2_one(&s->ac[s->jh[t]], s->jc[t]);
        }
    for (;;) {
        const int j = atomic_fetch_add(&s->next, 1);
        if (j >= 2 * nt) break;
        const int t = j < nt ? j : j - nt;
        if (j < nt) max_job(&s->ac[s->jh[t]], s->jc[t]);
        else sm2_one(&s->ac[s->jh[t]], s->jc[t]);
    }
}
static int mbh_attn16c(const mbh_op *op, uint8_t *base);
static int mbh_attn16d(const mbh_op *op, uint8_t *base);
int mbh_attn16b(const mbh_op *op, uint8_t *base)
{
    if ((op->ip[17] & 16) && mbh_nworkers() >= 2) {         /* htp-qnn252-r3-tf: one continuous pipeline per op */
        const int e = mbh_attn16d(op, base);
        if (e != AEE_ENOMEMORY && e != AEE_EUNSUPPORTED) return e;
    }
    if ((op->ip[17] & 4) && mbh_nworkers() >= 2) {          /* htp-qnn252-tf: cross-group pipelined variant */
        const int e = mbh_attn16c(op, base);
        if (e != AEE_ENOMEMORY) return e;
    }
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int Sqp = (Sq + 63) & ~63, Skp = (Sk + 63) & ~63, Dp = (D + 63) & ~63;
    if (Sqp > 1024 || Skp > 1024 || Dp > 128 || mbh_nworkers() < 2) return AEE_EUNSUPPORTED;
    const int nkt = Skp / 32, nqt = Sqp / 32, kd = Dp / 32, ndt = Dp / 32;
    const int kc = getenv_kc(op) ? 2 * kd : kd;
    const uint32_t matq = al((uint32_t)Sqp * Dp * 2, 2048), matk = al((uint32_t)Skp * Dp * 2, 2048);
    ab_lay L;
    uint32_t o = 0;
    L.Qs = o; o += matq; L.Ks = o; o += matk; L.Vs = o; o += matk;   /* Qs, Ks, Vs contiguous (zeroed once) */
    L.Qt = o; o += matq; L.Vt = o; o += matk; L.Ot = o; o += matq; L.Os = o; o += matq;
    L.Kc = o; o += 2 * matk; L.km = o; o += 2048;
    L.Ka = o; o += (uint32_t)nkt * kc * T16; L.Qw = o; o += (uint32_t)nqt * kc * T16; L.Va = o; o += (uint32_t)ndt * nkt * T16;
    L.P = o; o += (uint32_t)nqt * nkt * T16; L.Oa = o; o += (uint32_t)ndt * nqt * T16;
    L.B2s = o; o += (uint32_t)nqt * 256; L.B3s = o; o += (uint32_t)nqt * 256;
    L.size = al(o, 2048);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Mt = NULL;
    if (op->ip[15]) { Mt = V + off; off += (uint32_t)nqt * nkt * T16; }
    uint8_t *B1 = V + off; off += 2048;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    const uint32_t avail = g_vtcm_size > off ? g_vtcm_size - off : 0;
    int G = (int)(avail / L.size);
    if (G > AB_MAXG) G = AB_MAXG;
    if (G * nqt > 64) G = 64 / nqt;
    if (G > BH) G = BH;
    if (G < 1) return AEE_ENOMEMORY;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    const uint16_t hscale = op->ip[11] ? (uint16_t)op->ip[11] : attn_hscale(D);
    const uint32_t qrs = op->ip[3] ? op->ip[3] : D, krs = op->ip[5] ? op->ip[5] : D, vrs = op->ip[7] ? op->ip[7] : D,
                   yrs = op->ip[9] ? op->ip[9] : D;
    const size_t qhs = op->ip[3] ? op->ip[4] : (size_t)Sq * D, khs = op->ip[5] ? op->ip[6] : (size_t)Sk * D,
                 vhs = op->ip[7] ? op->ip[8] : (size_t)Sk * D, yhs = op->ip[9] ? op->ip[10] : (size_t)Sq * D;
    int last = -1;
    if (Mt) last = mbh_dma_1d(Mt, base + op->cs, (uint32_t)nqt * nkt * T16);
    for (int i = 0; i < 64; i++) ((uint16_t *)B1)[i] = (i & 1) ? 0 : hscale;
    for (int i = 64; i < 128; i++) ((uint16_t *)B1)[i] = 0;
    ab_ctx A;
    at_ctx ac[AB_MAXG];
    sm4_ctx S4;
    A.L = &L; A.ac = ac; A.Sq = Sq; A.Sk = Sk; A.Sqp = Sqp; A.Skp = Skp; A.Dp = Dp; A.kd = kd; A.kc = kc; A.nkt = nkt; A.nqt = nqt;
    A.ndt = ndt; A.tb = tb;
    A.wt = (op->ip[17] & 2) && Dp == 64;
    A.vaoff = 0;
    for (int h = 0; h < G; h++) {
        uint8_t *hb = V + off + (size_t)h * L.size;
        A.hb[h] = hb;
        for (uint32_t i = 0; i < matq + 2 * matk; i += 128) vst(hb + L.Qs + i, Q6_V_vzero());
        for (uint32_t i = 0; i < 2 * matk; i += 128) vst(hb + L.Kc + i, Q6_V_vzero());
        at_ctx *c = &ac[h];
        memset(c, 0, sizeof *c);
        c->P = hb + L.P; c->S = Sk; c->Sp = Sqp; c->Dp = Dp; c->nkt = nkt; c->kd = kd; c->ndt = ndt;
        c->B2s = hb + L.B2s; c->B3s = hb + L.B3s; c->hscale = hscale; c->hexp = op->ip[13] == 0 || Mt != NULL; c->Mt = Mt;
    }
    mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    for (int h0 = 0; h0 < BH; h0 += G) {
        const int g = BH - h0 < G ? BH - h0 : G;
        uint64_t t0 = mbh_qt();
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            const int b = h0 + h;
            mbh_dma_2d(hb + L.Qs, q + b * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2);
            mbh_dma_2d(hb + L.Ks, k + b * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2);
            mbh_dma_2d(hb + L.Vs, v + b * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2);
        }
        mbh_dma_drain();
        g_lstat[23] += mbh_qt() - t0;
        A.G = g;
        atomic_store(&A.next, 0);
        mbh_parallel(ab_prep_task, &A, nw);
        uint64_t t1 = mbh_qt();
        g_astat[0] += t1 - t0;
        S4.ac = ac; S4.G = g; S4.nqt = nqt; S4.sp = 0;
        for (int h = 0, t = 0; h < g; h++)
            for (int cq = 0; cq < nqt; cq++, t++) { S4.jh[t] = (uint8_t)h; S4.jc[t] = (uint8_t)cq; }
        for (int h = 0; h < g; h++) {
            atomic_store(&ac[h].ready, 0);
            atomic_store(&ac[h].ready1, 0);
            for (int cq = 0; cq < nqt; cq++) atomic_store(&ac[h].maxdone[cq], 0);
        }
        atomic_store(&S4.next, 0);
        mbh_launch(sm4_task, &S4, nw);
        hmx_bias(B1);
        const int kc1 = (op->ip[17] & 1) ? kd : kc;         /* ip[17] bit 0 (htp-dav2): pass 1 (maxima only) on the hi key limb */
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc1, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready1, cq + 1);
            }
        }
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                while (!atomic_load(&ac[h].maxdone[cq])) { MBH_SPIN(); }
                hmx_bias(hb + L.B2s + (size_t)cq * 256);
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready, cq + 1);
            }
        }
        uint64_t t2 = mbh_qt();
        g_astat[1] += t2 - t1;
        mbh_join(sm4_task, &S4);
        uint64_t t3 = mbh_qt();
        g_astat[2] += t3 - t2;
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                hmx_bias(hb + L.B3s + (size_t)cq * 256);
                for (int dt = 0; dt < ndt; dt++)
                    hmx_tile(hb + L.Va + (size_t)dt * nkt * T16, hb + L.P + (size_t)cq * nkt * T16, nkt, hb + L.Oa + ((size_t)dt * nqt + cq) * T16);
            }
        }
        MBH_SYNCHT();
        atomic_store(&A.next, 0);
        mbh_parallel(ab_unpack_task, &A, nw);
        for (int h = 0; h < g; h++)
            last = mbh_dma_2d(y + (h0 + h) * yhs, A.hb[h] + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
        mbh_dma_wait(last);
        g_astat[3] += mbh_qt() - t3;
    }
    return 0;
}

/* htp-qnn252-tf (ip[17] bit 2, set by src/htp_tf.c attf): mbh_attn16b with the head groups software-pipelined. The q / k / v
 * rows of group g+1 are UDMA'd as soon as the prep of group g has consumed Qs / Ks / Vs; the prep (transposes, key
 * centring, packs) of group g+1 runs on the workers while the executor issues HMX pass 3 of group g (V^T tiles
 * double-buffered by group parity); the output UDMA of group g is waited for only before group g+1's unpack reuses Os.
 * Same tiles, same HMX passes, same worker arithmetic as mbh_attn16b: byte-identical outputs. */
static int mbh_attn16c(const mbh_op *op, uint8_t *base)
{
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int Sqp = (Sq + 63) & ~63, Skp = (Sk + 63) & ~63, Dp = (D + 63) & ~63;
    if (Sqp > 1024 || Skp > 1024 || Dp > 128) return AEE_EUNSUPPORTED;
    const int nkt = Skp / 32, nqt = Sqp / 32, kd = Dp / 32, ndt = Dp / 32;
    const int kc = getenv_kc(op) ? 2 * kd : kd;
    const int wt = (op->ip[17] & 2) && Dp == 64;
    const int sp = (op->ip[17] & 8) != 0;                        /* single-pass scores (opt-in) */
    const uint32_t matq = al((uint32_t)Sqp * Dp * 2, 2048), matk = al((uint32_t)Skp * Dp * 2, 2048);
    ab_lay L;
    uint32_t o = 0;
    L.Qs = o; o += matq; L.Ks = o; o += matk; L.Vs = o; o += matk;
    if (wt) { L.Qt = L.Vt = L.Ot = 0; } else { L.Qt = o; o += matq; L.Vt = o; o += matk; L.Ot = o; o += matq; }
    L.Os = o; o += matq;
    if (kc != kd) { L.Kc = o; o += 2 * matk; } else L.Kc = 0;
    L.km = o; o += 2048;
    L.Ka = o; o += (uint32_t)nkt * kc * T16; L.Qw = o; o += (uint32_t)nqt * kc * T16;
    L.Va = o; o += 2 * (uint32_t)ndt * nkt * T16;                 /* two V^T buffers (group parity) */
    L.P = o; o += (uint32_t)nqt * nkt * T16; L.Oa = o; o += (uint32_t)ndt * nqt * T16;
    L.B2s = o; o += (uint32_t)nqt * 256; L.B3s = o; o += (uint32_t)nqt * 256;
    L.size = al(o, 2048);
    const uint32_t vab = (uint32_t)ndt * nkt * T16;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Mt = NULL;
    if (op->ip[15]) { Mt = V + off; off += (uint32_t)nqt * nkt * T16; }
    uint8_t *B1 = V + off; off += 2048;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    const uint32_t avail = g_vtcm_size > off ? g_vtcm_size - off : 0;
    int G = (int)(avail / L.size);
    if (G > AB_MAXG) G = AB_MAXG;
    if (G * nqt > 64) G = 64 / nqt;
    if (G > BH) G = BH;
    if (G < 1) return AEE_ENOMEMORY;
    if (G >= BH) return AEE_ENOMEMORY;                           /* one group: nothing to pipeline (mbh_attn16b) */
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    const uint16_t hscale = op->ip[11] ? (uint16_t)op->ip[11] : attn_hscale(D);
    const uint32_t qrs = op->ip[3] ? op->ip[3] : D, krs = op->ip[5] ? op->ip[5] : D, vrs = op->ip[7] ? op->ip[7] : D,
                   yrs = op->ip[9] ? op->ip[9] : D;
    const size_t qhs = op->ip[3] ? op->ip[4] : (size_t)Sq * D, khs = op->ip[5] ? op->ip[6] : (size_t)Sk * D,
                 vhs = op->ip[7] ? op->ip[8] : (size_t)Sk * D, yhs = op->ip[9] ? op->ip[10] : (size_t)Sq * D;
    int last = -1;
    if (Mt) last = mbh_dma_1d(Mt, base + op->cs, (uint32_t)nqt * nkt * T16);
    for (int i = 0; i < 64; i++) ((uint16_t *)B1)[i] = (i & 1) ? 0 : hscale;
    for (int i = 64; i < 128; i++) ((uint16_t *)B1)[i] = 0;
    ab_ctx A, U;
    at_ctx ac[AB_MAXG];
    sm4_ctx S4;
    A.L = &L; A.ac = ac; A.Sq = Sq; A.Sk = Sk; A.Sqp = Sqp; A.Skp = Skp; A.Dp = Dp; A.kd = kd; A.kc = kc; A.nkt = nkt; A.nqt = nqt;
    A.ndt = ndt; A.tb = tb; A.wt = wt; A.vaoff = 0;
    for (int h = 0; h < G; h++) {
        uint8_t *hb = V + off + (size_t)h * L.size;
        A.hb[h] = hb;
        for (uint32_t i = 0; i < matq + 2 * matk; i += 128) vst(hb + L.Qs + i, Q6_V_vzero());
        if (kc != kd) for (uint32_t i = 0; i < 2 * matk; i += 128) vst(hb + L.Kc + i, Q6_V_vzero());
        at_ctx *c = &ac[h];
        memset(c, 0, sizeof *c);
        c->P = hb + L.P; c->S = Sk; c->Sp = Sqp; c->Dp = Dp; c->nkt = nkt; c->kd = kd; c->ndt = ndt;
        c->B2s = hb + L.B2s; c->B3s = hb + L.B3s; c->hscale = hscale; c->hexp = op->ip[13] == 0 || Mt != NULL; c->Mt = Mt;
    }
    U = A;
    mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    #define QKV_IN(h0_, g_) for (int h = 0; h < (g_); h++) { \
            uint8_t *hb = A.hb[h]; const int b = (h0_) + h; \
            mbh_dma_2d(hb + L.Qs, q + b * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2); \
            mbh_dma_2d(hb + L.Ks, k + b * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2); \
            last = mbh_dma_2d(hb + L.Vs, v + b * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2); }
    uint64_t t0 = mbh_qt();
    {
        const int g = BH < G ? BH : G;
        QKV_IN(0, g);
        mbh_dma_wait(last);
        g_lstat[23] += mbh_qt() - t0;
        A.G = g; A.vaoff = 0;
        atomic_store(&A.next, 0);
        mbh_parallel(ab_prep_task, &A, nw);
    }
    g_astat[0] += mbh_qt() - t0;
    int inl = -1, outl = -1;
    for (int h0 = 0, gi = 0; h0 < BH; h0 += G, gi++) {
        const int g = BH - h0 < G ? BH - h0 : G;
        const int h1 = h0 + G, g1 = h1 < BH ? (BH - h1 < G ? BH - h1 : G) : 0;
        uint64_t t1 = mbh_qt();
        if (g1) { QKV_IN(h1, g1); inl = last; }                   /* Qs / Ks / Vs are free: prep(g) is done */
        S4.ac = ac; S4.G = g; S4.nqt = nqt; S4.sp = sp;
        for (int h = 0, t = 0; h < g; h++)
            for (int cq = 0; cq < nqt; cq++, t++) { S4.jh[t] = (uint8_t)h; S4.jc[t] = (uint8_t)cq; }
        for (int h = 0; h < g; h++) {
            atomic_store(&ac[h].ready, 0);
            atomic_store(&ac[h].ready1, 0);
            for (int cq = 0; cq < nqt; cq++) atomic_store(&ac[h].maxdone[cq], 0);
        }
        atomic_store(&S4.next, 0);
        mbh_launch(sm4_task, &S4, nw);
        hmx_bias(B1);
        const int kc1 = (op->ip[17] & 1) ? kd : kc;
        for (int h = 0; h < g && !sp; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc1, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready1, cq + 1);
            }
        }
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                if (!sp) {
                    while (!atomic_load(&ac[h].maxdone[cq])) { MBH_SPIN(); }
                    hmx_bias(hb + L.B2s + (size_t)cq * 256);
                }
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready, cq + 1);
            }
        }
        uint64_t t2 = mbh_qt();
        g_astat[1] += t2 - t1;
        mbh_join(sm4_task, &S4);
        uint64_t t3 = mbh_qt();
        g_astat[2] += t3 - t2;
        const uint32_t vcur = (gi & 1) ? vab : 0;
        if (g1) {                                                  /* prep(g+1) on the workers during pass 3 of g */
            mbh_dma_wait(inl);
            A.G = g1; A.vaoff = vcur ^ vab;
            atomic_store(&A.next, 0);
            mbh_launch(ab_prep_task, &A, nw);
        }
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A.hb[h];
            for (int cq = 0; cq < nqt; cq++) {
                hmx_bias(hb + L.B3s + (size_t)cq * 256);
                for (int dt = 0; dt < ndt; dt++)
                    hmx_tile(hb + L.Va + vcur + (size_t)dt * nkt * T16, hb + L.P + (size_t)cq * nkt * T16, nkt, hb + L.Oa + ((size_t)dt * nqt + cq) * T16);
            }
        }
        MBH_SYNCHT();
        if (g1) mbh_join(ab_prep_task, &A);
        mbh_dma_wait(outl);                                        /* Os of the previous group drained */
        U.G = g;
        atomic_store(&U.next, 0);
        mbh_parallel(ab_unpack_task, &U, nw);
        for (int h = 0; h < g; h++)
            outl = mbh_dma_2d(y + (h0 + h) * yhs, A.hb[h] + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
        g_astat[3] += mbh_qt() - t3;
    }
    #undef QKV_IN
    mbh_dma_wait(outl);
    return 0;
}

/* ======================= htp-qnn252-r3-tf: mbh_attn16d (ip[17] bit 4) =======================
 * mbh_attn16c as one continuous pipeline per op: the executor only issues HMX (P1, P2, P3 of every head group back to
 * back) and the UDMA; the three workers run one ordered job list with per-job dependency flags instead of a launch /
 * join per phase: per group g [max(g, h, cq)] [softmax(g, h, cq)] [prep(g+1, h): keys / Q^T + V^T as two jobs]
 * [unpack(g, h, 4 query tiles)]. P3 of (h, cq) starts as soon as softmax (h, cq) is done (no softmax tail), the next
 * group's P1 for head h as soon as its prep is done (the first group's staging overlaps P1 of its earlier heads), the
 * unpack overlaps the next group's HMX. Same tiles, the same HMX passes in the same order per output tile, the same worker
 * arithmetic (max_job, sm2_one, sp_pre, kc_task, pk_task, wt32_tiles, the unpack word transpose): byte-identical to
 * mbh_attn16c. Dependencies use monotonic counters (no reset races); job order is topological in the executor's order. */
#define AD_MAXJ 1024
enum { AD_MAX = 0, AD_SM = 1, AD_PK = 2, AD_PQ = 3, AD_UP = 4, AD_PV = 5 };
typedef struct {
    const ab_lay *L;
    uint8_t *hb[AB_MAXG];
    at_ctx ac[2][AB_MAXG];                 /* per group parity */
    atomic_int smd[2][AB_MAXG][32];        /* softmax (g, h, cq) done, per parity */
    atomic_int dmagen[AB_MAXG];            /* groups whose q / k / v for slot h have landed */
    atomic_int p2gen[AB_MAXG];             /* groups whose P2 for slot h is done (Ka / Qw free) */
    atomic_int prepcnt[AB_MAXG];           /* key / Q^T prep jobs done for slot h (2 per group) */
    atomic_int pvcnt[AB_MAXG];             /* V^T prep jobs done for slot h (1 per group) */
    atomic_int p3seq[AB_MAXG];             /* g * nqt + query tiles whose P3 for slot h is done */
    atomic_int upcnt[AB_MAXG];             /* unpack jobs done for slot h */
    atomic_int next;
    uint32_t job[AD_MAXJ];                 /* type | g << 4 | h << 12 | cq << 20 */
    int nj, G, BH, Sk, Skp, Sqp, Dp, kd, kc, nkt, nqt, ndt, sp, nuj;
    uint32_t vab;
    HVX_Vector *tb;
    uint64_t busy[8];                      /* worker ticks per job type (profiling) */
} ad_ctx;
#define AD_UPQ 4                            /* query tiles per unpack job */
/* max_job with the score vectors read linearly (vector p of tile cq at p * 128: tiles are 16 vectors) and four chains;
 * binary16 max is exact, so the maxima equal max_job's */
static void ad_max(at_ctx *c, int cq)
{
    const int S = c->S, nkt = c->nkt, npv = (S + 1) / 2;
    const uint8_t *T = c->P + (size_t)cq * nkt * T16;
    const uint8_t *Mq = c->Mt ? c->Mt + (size_t)cq * nkt * T16 : NULL;
    const HVX_Vector ninf = Q6_V_vsplat_R(0xfc00fc00);
    HVX_Vector m0 = ninf, m1 = ninf, m2 = ninf, m3 = ninf;
    const int nf = npv - 1;                    /* the last vector may hold a pad key */
    int p = 0;
    if (Mq) {
        for (; p + 4 <= nf; p += 4) {
            const HVX_Vector *t = (const HVX_Vector *)(T + (size_t)p * 128), *m = (const HVX_Vector *)(Mq + (size_t)p * 128);
            m0 = Q6_Vhf_vmax_VhfVhf(m0, hadd(t[0], m[0])); m1 = Q6_Vhf_vmax_VhfVhf(m1, hadd(t[1], m[1]));
            m2 = Q6_Vhf_vmax_VhfVhf(m2, hadd(t[2], m[2])); m3 = Q6_Vhf_vmax_VhfVhf(m3, hadd(t[3], m[3]));
        }
        for (; p < nf; p++) m0 = Q6_Vhf_vmax_VhfVhf(m0, hadd(vld(T + (size_t)p * 128), vld(Mq + (size_t)p * 128)));
    } else {
        for (; p + 8 <= nf; p += 8) {
            const HVX_Vector *t = (const HVX_Vector *)(T + (size_t)p * 128);
            m0 = Q6_Vhf_vmax_VhfVhf(m0, t[0]); m1 = Q6_Vhf_vmax_VhfVhf(m1, t[1]);
            m2 = Q6_Vhf_vmax_VhfVhf(m2, t[2]); m3 = Q6_Vhf_vmax_VhfVhf(m3, t[3]);
            m0 = Q6_Vhf_vmax_VhfVhf(m0, t[4]); m1 = Q6_Vhf_vmax_VhfVhf(m1, t[5]);
            m2 = Q6_Vhf_vmax_VhfVhf(m2, t[6]); m3 = Q6_Vhf_vmax_VhfVhf(m3, t[7]);
        }
        for (; p < nf; p++) m0 = Q6_Vhf_vmax_VhfVhf(m0, vld(T + (size_t)p * 128));
    }
    for (; p < npv; p++) {
        HVX_Vector x = vld(T + (size_t)p * 128);
        if (Mq) x = hadd(x, vld(Mq + (size_t)p * 128));
        if (2 * p + 1 >= S) x = Q6_V_vmux_QVV(Q6_Q_vand_VR(Q6_V_vsplat_R(0x0000ffff), -1), x, ninf);
        m0 = Q6_Vhf_vmax_VhfVhf(m0, x);
    }
    const HVX_Vector m = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(m0, m1), Q6_Vhf_vmax_VhfVhf(m2, m3));
    const HVX_VectorPair dm = Q6_W_vdeal_VVR(m, m, -2);
    const HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(dm), Q6_V_hi_W(dm));
    const HVX_Vector neg = Q6_V_vxor_VV(mx, Q6_V_vsplat_R(0x80008000));
    const HVX_VectorPair bw = Q6_W_vshuff_VVR(neg, Q6_V_vsplat_R((int32_t)(c->hscale | (uint32_t)c->hscale << 16)), -2);
    HVX_Vector *bb = (HVX_Vector *)(c->B2s + (size_t)cq * 256);
    bb[0] = Q6_V_lo_W(bw);
    bb[1] = Q6_V_vzero();
    atomic_store(&c->maxdone[cq], 1);
}
/* kc_task's arithmetic, two rows per step (independent rows: the same values) */
static void ad_kc(const uint16_t *Ks, uint16_t *Kc, const float *mean, int S, int Dp)
{
    for (int sg = 0; sg < Dp / 64; sg++) {
        const HVX_Vector me = vld(mean + 64 * sg), mo = vld(mean + 64 * sg + 32);
        int j = 0;
        for (; j + 2 <= S; j += 2) {
            const HVX_VectorPair wa = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg)), wb = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)(j + 1) * Dp + 64 * sg));
            const HVX_Vector ea = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(wa), me), oa = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(wa), mo);
            const HVX_Vector eb = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(wb), me), ob = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(wb), mo);
            const HVX_Vector ka = Q6_Vhf_vcvt_VsfVsf(ea, oa), kb = Q6_Vhf_vcvt_VsfVsf(eb, ob);
            const HVX_VectorPair va = Q6_Wsf_vcvt_Vhf(ka), vb = Q6_Wsf_vcvt_Vhf(kb);
            const HVX_Vector la = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vsub_VsfVsf(ea, Q6_V_lo_W(va)), Q6_Vsf_vsub_VsfVsf(oa, Q6_V_hi_W(va)));
            const HVX_Vector lb = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vsub_VsfVsf(eb, Q6_V_lo_W(vb)), Q6_Vsf_vsub_VsfVsf(ob, Q6_V_hi_W(vb)));
            vst(Kc + (size_t)j * 2 * Dp + 64 * sg, ka);
            vst(Kc + (size_t)j * 2 * Dp + Dp + 64 * sg, la);
            vst(Kc + (size_t)(j + 1) * 2 * Dp + 64 * sg, kb);
            vst(Kc + (size_t)(j + 1) * 2 * Dp + Dp + 64 * sg, lb);
        }
        for (; j < S; j++) {
            const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg));
            const HVX_Vector e = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(w2), me), o = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(w2), mo);
            const HVX_Vector k1 = Q6_Vhf_vcvt_VsfVsf(e, o);
            const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(k1);
            vst(Kc + (size_t)j * 2 * Dp + 64 * sg, k1);
            vst(Kc + (size_t)j * 2 * Dp + Dp + 64 * sg, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vsub_VsfVsf(e, Q6_V_lo_W(w1)), Q6_Vsf_vsub_VsfVsf(o, Q6_V_hi_W(w1))));
        }
    }
}
/* r4-clip: ad_kc with k - kmean as RN(-kmean + k) (widening multiply-accumulate by 1: exact product, one rounding) and
 * the second limb's e - RN16(e) as RN(e + RN16(e) x -1): the same fp32 values, 2 widening ops instead of 2 converts + 4 subs */
static void ad_kc4(const uint16_t *Ks, uint16_t *Kc, const float *mean, int S, int Dp)
{
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00), mone = Q6_Vh_vsplat_R(0xBC00), sgn = Q6_V_vsplat_R(0x80000000);
    for (int sg = 0; sg < Dp / 64; sg++) {
        const HVX_Vector nme = Q6_V_vxor_VV(vld(mean + 64 * sg), sgn), nmo = Q6_V_vxor_VV(vld(mean + 64 * sg + 32), sgn);
        const HVX_VectorPair nm = Q6_W_vcombine_VV(nmo, nme);
        int j = 0;
        for (; j + 2 <= S; j += 2) {
            const HVX_VectorPair wa = Q6_Wsf_vmpyacc_WsfVhfVhf(nm, vld(Ks + (size_t)j * Dp + 64 * sg), one);
            const HVX_VectorPair wb = Q6_Wsf_vmpyacc_WsfVhfVhf(nm, vld(Ks + (size_t)(j + 1) * Dp + 64 * sg), one);
            const HVX_Vector ka = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(wa), Q6_V_hi_W(wa)), kb = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(wb), Q6_V_hi_W(wb));
            const HVX_VectorPair la = Q6_Wsf_vmpyacc_WsfVhfVhf(wa, ka, mone), lb = Q6_Wsf_vmpyacc_WsfVhfVhf(wb, kb, mone);
            vst(Kc + (size_t)j * 2 * Dp + 64 * sg, ka);
            vst(Kc + (size_t)j * 2 * Dp + Dp + 64 * sg, Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(la), Q6_V_hi_W(la)));
            vst(Kc + (size_t)(j + 1) * 2 * Dp + 64 * sg, kb);
            vst(Kc + (size_t)(j + 1) * 2 * Dp + Dp + 64 * sg, Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(lb), Q6_V_hi_W(lb)));
        }
        for (; j < S; j++) {
            const HVX_VectorPair wa = Q6_Wsf_vmpyacc_WsfVhfVhf(nm, vld(Ks + (size_t)j * Dp + 64 * sg), one);
            const HVX_Vector ka = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(wa), Q6_V_hi_W(wa));
            const HVX_VectorPair la = Q6_Wsf_vmpyacc_WsfVhfVhf(wa, ka, mone);
            vst(Kc + (size_t)j * 2 * Dp + 64 * sg, ka);
            vst(Kc + (size_t)j * 2 * Dp + Dp + 64 * sg, Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(la), Q6_V_hi_W(la)));
        }
    }
}
static inline void ad_spin(atomic_int *a, int v) { while (atomic_load(a) < v) { MBH_SPIN(); } }
static void ad_prep_keys(ad_ctx *a, int g, int h, int w)
{
    (void)w;
    const ab_lay *L = a->L;
    uint8_t *B = a->hb[h];
    const uint16_t *Ks = (const uint16_t *)(B + L->Ks);
    uint16_t *Kc = (uint16_t *)(B + L->Kc);
    float *kmean = (float *)(B + L->km);
    uint8_t *Ka = B + L->Ka;
    const int Dp = a->Dp;
    (void)g;
    if (a->kc != a->kd && !g_r4k0) {                            /* r4-clip: the same sums / differences with widening hf ops */
        for (int sg = 0; sg < Dp / 64; sg++) {
            HVX_VectorPair W = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
            const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
            for (int j = 0; j < a->Sk; j++) W = Q6_Wsf_vmpyacc_WsfVhfVhf(W, vld(Ks + (size_t)j * Dp + 64 * sg), one);   /* RN(s + k) */
            const HVX_Vector invS = fsplat(1.0f / (float)a->Sk);
            vst(kmean + 64 * sg, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(W), invS));
            vst(kmean + 64 * sg + 32, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(W), invS));
        }
        ad_kc4(Ks, Kc, kmean, a->Sk, Dp);
        pk_ctx p1 = {Kc, Ka, a->Skp, 2 * Dp, 0, a->kc, 0};
        atomic_store(&p1.next, 0);
        pk_task(&p1, w, 1);
    } else if (a->kc != a->kd) {
        for (int sg = 0; sg < Dp / 64; sg++) {
            HVX_Vector se = Q6_V_vzero(), so = Q6_V_vzero();
            for (int j = 0; j < a->Sk; j++) {
                const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(Ks + (size_t)j * Dp + 64 * sg));
                se = Q6_Vsf_vadd_VsfVsf(se, Q6_V_lo_W(w2));
                so = Q6_Vsf_vadd_VsfVsf(so, Q6_V_hi_W(w2));
            }
            const HVX_Vector invS = fsplat(1.0f / (float)a->Sk);
            vst(kmean + 64 * sg, Q6_Vsf_vmpy_VsfVsf(se, invS));
            vst(kmean + 64 * sg + 32, Q6_Vsf_vmpy_VsfVsf(so, invS));
        }
        ad_kc(Ks, Kc, kmean, a->Sk, Dp);
        pk_ctx p1 = {Kc, Ka, a->Skp, 2 * Dp, 0, a->kc, 0};
        atomic_store(&p1.next, 0);
        pk_task(&p1, w, 1);
    } else {
        pk_ctx p1 = {Ks, Ka, a->Skp, Dp, 0, a->kd, 0};
        atomic_store(&p1.next, 0);
        pk_task(&p1, w, 1);
    }
}
static void ad_prep_qv(ad_ctx *a, int g, int h, int w, int vonly)
{
    const ab_lay *L = a->L;
    uint8_t *B = a->hb[h];
    const uint16_t *Qs = (const uint16_t *)(B + L->Qs), *Vs = (const uint16_t *)(B + L->Vs);
    uint8_t *Qw = B + L->Qw, *Va = B + L->Va + ((g & 1) ? a->vab : 0);
    const int Dp = a->Dp, kd = a->kd, kc = a->kc;
    HVX_Vector *ta = a->tb + (size_t)w * 128, *tbb = ta + 64;
    if (!g_r4old) {                                              /* r4-clip: the same shuffles in register blocks */
        if (vonly) {
            for (int kt = 0; kt < a->nkt; kt++)
                wt32_blk((const uint8_t *)(Vs + (size_t)kt * 32 * Dp), (size_t)Dp * 2, (size_t)Dp * 32, Va + (size_t)kt * T16, 128,
                         (size_t)a->nkt * T16, ta);
            return;
        }
        for (int cq = 0; cq < a->nqt; cq++)
            wt32_blk((const uint8_t *)(Qs + (size_t)cq * 32 * Dp), (size_t)Dp * 2, (size_t)Dp * 32, Qw + (size_t)cq * kc * T16, 128, T16, ta);
    } else {
    if (vonly) {
        for (int kt = 0; kt < a->nkt; kt++) wt32_tiles(Vs + (size_t)kt * 32 * Dp, Dp, ta, tbb, Va + (size_t)kt * T16, (size_t)a->nkt * T16);
        return;
    }
    for (int cq = 0; cq < a->nqt; cq++) wt32_tiles(Qs + (size_t)cq * 32 * Dp, Dp, ta, tbb, Qw + (size_t)cq * kc * T16, T16);
    }
    if (kc != kd)
        for (int cq = 0; cq < a->nqt; cq++)
            for (int t = 0; t < kd; t++) {
                const HVX_Vector *s0 = (const HVX_Vector *)(Qw + ((size_t)cq * kc + t) * T16);
                HVX_Vector *d0 = (HVX_Vector *)(Qw + ((size_t)cq * kc + kd + t) * T16);
                for (int i = 0; i < 16; i++) d0[i] = s0[i];
            }
}
static void ad_unpack(ad_ctx *a, int h, int cq0, int w)
{
    const ab_lay *L = a->L;
    HVX_Vector *x = a->tb + (size_t)w * 128, *y = x + 64;
    uint8_t *B = a->hb[h];
    const uint8_t *O = B + L->Oa;
    const int cqe = cq0 + AD_UPQ < a->nqt ? cq0 + AD_UPQ : a->nqt;
    if (!g_r4old) {                                              /* r4-clip: the same shuffles in register blocks */
        for (int cq = cq0; cq < cqe; cq++)
            wt32_blk(O + (size_t)cq * T16, 128, (size_t)a->nqt * T16, B + L->Os + (size_t)cq * 32 * a->Dp * 2, (size_t)a->Dp * 2,
                     (size_t)a->Dp * 32, x);
        return;
    }
    for (int cq = cq0; cq < cqe; cq++) {
        for (int p = 0; p < 32; p++) x[p] = vld(O + ((size_t)(p >> 4) * a->nqt + cq) * T16 + (p & 15) * 128);
        for (int round = 0; round < 5; round++) {
            HVX_Vector *s = (round & 1) ? y : x, *d = (round & 1) ? x : y;
            for (int i = 0; i < 16; i++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(s[i + 16], s[i], -4);
                d[2 * i] = Q6_V_lo_W(q);
                d[2 * i + 1] = Q6_V_hi_W(q);
            }
        }
        uint16_t *Os = (uint16_t *)(B + L->Os) + (size_t)cq * 32 * a->Dp;
        for (int i = 0; i < 32; i++) vst(Os + (size_t)i * a->Dp, y[i]);
    }
}
static void ad_task(void *vc, int w, int nw)
{
    (void)nw;
    ad_ctx *a = vc;
    if (w == 0) return;                                          /* the executor issues HMX only */
    for (;;) {
        const int j = atomic_fetch_add(&a->next, 1);
        if (j >= a->nj) break;
        const uint32_t e = a->job[j];
        const int ty = e & 15, g = (e >> 4) & 255, h = (e >> 12) & 255, cq = (e >> 20) & 255;
        at_ctx *c = &a->ac[g & 1][h];
        uint64_t t0 = mbh_qt();
        switch (ty) {
        case AD_MAX: ad_spin(&c->ready1, cq + 1); t0 = mbh_qt(); ad_max(c, cq); break;   /* waits P1 (g, h, cq) */
        case AD_SM:
            ad_spin(&c->ready, cq + 1);
            t0 = mbh_qt();
            if (a->sp) { sp_pre(c, cq); if (!c->hexp) sm2_one(c, cq); }
            else sm2_one(c, cq);                                 /* waits P2 (g, h, cq) */
            atomic_store(&a->smd[g & 1][h][cq], 1);
            break;
        case AD_PK:
        case AD_PQ:
            ad_spin(&a->dmagen[h], g + 1);                       /* q / k / v of (g, h) landed */
            if (g) ad_spin(&a->p2gen[h], g);                     /* P2 (g - 1, h) done: Ka / Qw free */
            t0 = mbh_qt();
            if (ty == AD_PK) ad_prep_keys(a, g, h, w); else ad_prep_qv(a, g, h, w, 0);
            atomic_fetch_add(&a->prepcnt[h], 1);
            break;
        case AD_PV:                                              /* V^T tiles of parity g: P3 (g - 2) done before P1 (g - 1) */
            ad_spin(&a->dmagen[h], g + 1);
            t0 = mbh_qt();
            ad_prep_qv(a, g, h, w, 1);
            atomic_fetch_add(&a->pvcnt[h], 1);
            break;
        case AD_UP: {
            const int cqe = cq + AD_UPQ < a->nqt ? cq + AD_UPQ : a->nqt;
            ad_spin(&a->p3seq[h], g * a->nqt + cqe);             /* P3 (g, h, cq .. cqe) done (and Os free) */
            t0 = mbh_qt();
            ad_unpack(a, h, cq, w);
            atomic_fetch_add(&a->upcnt[h], 1);
            break;
        }
        }
        __atomic_fetch_add(&a->busy[ty], mbh_qt() - t0, __ATOMIC_RELAXED);
    }
}
static void ad_reset(ad_ctx *a, int par)
{
    for (int h = 0; h < a->G; h++) {
        at_ctx *c = &a->ac[par][h];
        atomic_store(&c->ready, 0);
        atomic_store(&c->ready1, 0);
        for (int cq = 0; cq < a->nqt; cq++) { atomic_store(&c->maxdone[cq], 0); atomic_store(&a->smd[par][h][cq], 0); }
    }
}
static int mbh_attn16d(const mbh_op *op, uint8_t *base)
{
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int Sqp = (Sq + 63) & ~63, Skp = (Sk + 63) & ~63, Dp = (D + 63) & ~63;
    if (Sqp > 1024 || Skp > 1024 || Dp != 64 || !(op->ip[17] & 2) || mbh_nworkers() < 2) return AEE_EUNSUPPORTED;
    const int nkt = Skp / 32, nqt = Sqp / 32, kd = Dp / 32, ndt = Dp / 32;
    const int kc = getenv_kc(op) ? 2 * kd : kd;
    const int sp = (op->ip[17] & 8) != 0;
    const uint32_t matq = al((uint32_t)Sqp * Dp * 2, 2048), matk = al((uint32_t)Skp * Dp * 2, 2048);
    ab_lay L;
    uint32_t o = 0;
    L.Qs = o; o += matq; L.Ks = o; o += matk; L.Vs = o; o += matk;
    L.Qt = L.Vt = L.Ot = 0;
    L.Os = o; o += matq;
    if (kc != kd) { L.Kc = o; o += 2 * matk; } else L.Kc = 0;
    L.km = o; o += 2048;
    L.Ka = o; o += (uint32_t)nkt * kc * T16; L.Qw = o; o += (uint32_t)nqt * kc * T16;
    L.Va = o; o += 2 * (uint32_t)ndt * nkt * T16;
    L.P = o; o += (uint32_t)nqt * nkt * T16; L.Oa = o; o += (uint32_t)ndt * nqt * T16;
    L.B2s = o; o += (uint32_t)nqt * 256; L.B3s = o; o += (uint32_t)nqt * 256;
    L.size = al(o, 2048);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Mt = NULL;
    if (op->ip[15]) { Mt = V + off; off += (uint32_t)nqt * nkt * T16; }
    uint8_t *B1 = V + off; off += 2048;
    HVX_Vector *tb = (HVX_Vector *)(V + off); off += 128u * 128 * MBH_MAXW;
    off = al(off, 2048);
    const uint32_t avail = g_vtcm_size > off ? g_vtcm_size - off : 0;
    int G = (int)(avail / L.size);
    if (G > AB_MAXG) G = AB_MAXG;
    if (G > BH) G = BH;
    if (G < 1 || nqt > 32) return AEE_ENOMEMORY;
    const int ng = (BH + G - 1) / G, nuj = (nqt + AD_UPQ - 1) / AD_UPQ;
    if ((size_t)ng * G * (2 * nqt + 3 + nuj) + 3 * G > AD_MAXJ || ng > 255) return AEE_ENOMEMORY;
    g_r4old = (op->ip[17] & 32) != 0;                            /* r4-clip: on for this op unless bit 5; reset at the end */
    g_r4z0 = g_r4old || (op->ip[17] & 64) != 0;
    g_r4k0 = g_r4old || (op->ip[17] & 128) != 0;
    static ad_ctx g_ad;                                          /* DDR (atomics), one executor */
    ad_ctx *A = &g_ad;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    const uint16_t hscale = op->ip[11] ? (uint16_t)op->ip[11] : attn_hscale(D);
    const uint32_t qrs = op->ip[3] ? op->ip[3] : D, krs = op->ip[5] ? op->ip[5] : D, vrs = op->ip[7] ? op->ip[7] : D,
                   yrs = op->ip[9] ? op->ip[9] : D;
    const size_t qhs = op->ip[3] ? op->ip[4] : (size_t)Sq * D, khs = op->ip[5] ? op->ip[6] : (size_t)Sk * D,
                 vhs = op->ip[7] ? op->ip[8] : (size_t)Sk * D, yhs = op->ip[9] ? op->ip[10] : (size_t)Sq * D;
    uint64_t t0 = mbh_qt();
    int last = -1;
    if (Mt) last = mbh_dma_1d(Mt, base + op->cs, (uint32_t)nqt * nkt * T16);
    for (int i = 0; i < 64; i++) ((uint16_t *)B1)[i] = (i & 1) ? 0 : hscale;
    for (int i = 64; i < 128; i++) ((uint16_t *)B1)[i] = 0;
    memset(A, 0, sizeof *A);
    A->L = &L; A->G = G; A->BH = BH; A->Sk = Sk; A->Skp = Skp; A->Sqp = Sqp; A->Dp = Dp; A->kd = kd; A->kc = kc;
    A->nkt = nkt; A->nqt = nqt; A->ndt = ndt; A->sp = sp; A->nuj = nuj; A->tb = tb; A->vab = (uint32_t)ndt * nkt * T16;
    int inl[AB_MAXG], outl[AB_MAXG], sig0 = 0, oiss[AB_MAXG] = { 0 };
    const int r4tail = !g_r4old && !(op->ip[17] & 256);         /* r4-clip: last group's output DMAs during its P3 phase */
    /* r4-clip: the first group's q / k / v DMAs issued before the staging pads are zeroed and the job list is built, and
     * only the pad rows zeroed when the DMA writes whole rows (D = Dp): the rows it writes are disjoint from them */
    const int padonly = !g_r4z0 && D == Dp, early = padonly;          /* a full zeroing must precede the DMA */
    for (int h = 0; h < G; h++) A->hb[h] = V + off + (size_t)h * L.size;
    if (early)
        for (int h = 0; h < (BH < G ? BH : G); h++) {
            uint8_t *hb = A->hb[h];
            mbh_dma_2d(hb + L.Qs, q + h * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2);
            mbh_dma_2d(hb + L.Ks, k + h * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2);
            inl[h] = mbh_dma_2d(hb + L.Vs, v + h * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2);
        }
    for (int h = 0; h < G; h++) {
        uint8_t *hb = A->hb[h];
        if (padonly) {
            for (uint32_t i = (uint32_t)Sq * Dp * 2; i < matq; i += 128) vst(hb + L.Qs + i, Q6_V_vzero());
            for (uint32_t i = (uint32_t)Sk * Dp * 2; i < matk; i += 128) { vst(hb + L.Ks + i, Q6_V_vzero()); vst(hb + L.Vs + i, Q6_V_vzero()); }
            if (kc != kd) for (uint32_t i = (uint32_t)Sk * Dp * 4; i < 2 * matk; i += 128) vst(hb + L.Kc + i, Q6_V_vzero());
        } else {
        for (uint32_t i = 0; i < matq + 2 * matk; i += 128) vst(hb + L.Qs + i, Q6_V_vzero());
        if (kc != kd) for (uint32_t i = 0; i < 2 * matk; i += 128) vst(hb + L.Kc + i, Q6_V_vzero());
        }
        for (int par = 0; par < 2; par++) {
            at_ctx *c = &A->ac[par][h];
            c->P = hb + L.P; c->S = Sk; c->Sp = Sqp; c->Dp = Dp; c->nkt = nkt; c->kd = kd; c->ndt = ndt;
            c->B2s = hb + L.B2s; c->B3s = hb + L.B3s; c->hscale = hscale; c->hexp = op->ip[13] == 0 || Mt != NULL; c->Mt = Mt;
        }
    }
    /* the job list */
    int nj = 0;
    #define AD_J(ty, g, h, cq) A->job[nj++] = (uint32_t)(ty) | (uint32_t)(g) << 4 | (uint32_t)(h) << 12 | (uint32_t)(cq) << 20
    for (int h = 0; h < (BH < G ? BH : G); h++) { AD_J(AD_PK, 0, h, 0); AD_J(AD_PQ, 0, h, 0); }
    for (int gi = 0; gi < ng; gi++) {
        const int g = BH - gi * G < G ? BH - gi * G : G, g1 = gi + 1 < ng ? (BH - (gi + 1) * G < G ? BH - (gi + 1) * G : G) : 0;
        if (!sp) for (int h = 0; h < g; h++) for (int cq = 0; cq < nqt; cq++) AD_J(AD_MAX, gi, h, cq);
        if (gi == 0) for (int h = 0; h < g; h++) AD_J(AD_PV, 0, h, 0);
        for (int h = 0; h < g; h++) for (int cq = 0; cq < nqt; cq++) AD_J(AD_SM, gi, h, cq);
        for (int h = 0; h < g1; h++) { AD_J(AD_PK, gi + 1, h, 0); AD_J(AD_PQ, gi + 1, h, 0); AD_J(AD_PV, gi + 1, h, 0); }
        for (int h = 0; h < g; h++) for (int cq = 0; cq < nqt; cq += AD_UPQ) AD_J(AD_UP, gi, h, cq);
    }
    #undef AD_J
    A->nj = nj;
    ad_reset(A, 0); ad_reset(A, 1);
    mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    {
        const int g = BH < G ? BH : G;
        for (int h = 0; h < g && !early; h++) {
            uint8_t *hb = A->hb[h];
            mbh_dma_2d(hb + L.Qs, q + h * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2);
            mbh_dma_2d(hb + L.Ks, k + h * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2);
            inl[h] = mbh_dma_2d(hb + L.Vs, v + h * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2);
        }
        atomic_store(&A->next, 0);
        mbh_launch(ad_task, A, nw);
        sig0 = early ? 1 : g;                                    /* r4-clip: later heads signalled ahead of their P1 */
        for (int h = 0; h < sig0; h++) { mbh_dma_wait(inl[h]); atomic_store(&A->dmagen[h], 1); }
    }
    for (int h = 0; h < G; h++) outl[h] = -1;
    uint64_t tw = 0, tp1 = 0, tp2 = 0, tp3 = 0, tw1 = 0, tw2 = 0, tw3 = 0, twe = 0;
    const int kc1 = (op->ip[17] & 1) ? kd : kc;
    for (int gi = 0; gi < ng; gi++) {
        const int h0 = gi * G, g = BH - h0 < G ? BH - h0 : G;
        const int h1 = h0 + G, g1 = h1 < BH ? (BH - h1 < G ? BH - h1 : G) : 0;
        if (gi) ad_reset(A, (gi + 1) & 1);                       /* the parity of group gi + 1 (= gi - 1: all its jobs done) */
        at_ctx *ac = A->ac[gi & 1];
        uint64_t a0 = mbh_qt();
        hmx_bias(B1);
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A->hb[h];
            if (gi == 0)                                         /* r4-clip: first-group DMAs signalled two heads ahead */
                while (sig0 < g && sig0 <= h + 2) { mbh_dma_wait(inl[sig0]); atomic_store(&A->dmagen[sig0], 1); sig0++; }
            uint64_t w0 = mbh_qt();
            ad_spin(&A->prepcnt[h], 2 * (gi + 1));
            tw1 += mbh_qt() - w0;
            if (sp) continue;
            for (int cq = 0; cq < nqt; cq++) {
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc1, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready1, cq + 1);
            }
        }
        if (gi == 0) while (sig0 < g) { mbh_dma_wait(inl[sig0]); atomic_store(&A->dmagen[sig0], 1); sig0++; }
        for (int h = 0; h < g1; h++) {                           /* Qs / Ks / Vs of slot h free (all three prep jobs of (gi, h)) */
            uint8_t *hb = A->hb[h];
            const int b = h1 + h;
            uint64_t w0 = mbh_qt();
            ad_spin(&A->pvcnt[h], gi + 1);
            tw1 += mbh_qt() - w0;
            mbh_dma_2d(hb + L.Qs, q + b * qhs, (uint32_t)D * 2, (uint32_t)Sq, (uint32_t)Dp * 2, qrs * 2);
            mbh_dma_2d(hb + L.Ks, k + b * khs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, krs * 2);
            inl[h] = mbh_dma_2d(hb + L.Vs, v + b * vhs, (uint32_t)D * 2, (uint32_t)Sk, (uint32_t)Dp * 2, vrs * 2);
        }
        uint64_t a1 = mbh_qt();
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A->hb[h];
            if (gi) {                                            /* unpack (gi - 1, h) done: its output UDMA */
                uint64_t w0 = mbh_qt();
                ad_spin(&A->upcnt[h], gi * nuj);
                tw2 += mbh_qt() - w0;
                outl[h] = mbh_dma_2d(y + (h0 - G + h) * yhs, hb + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
                if (h == g - 1)                                  /* a smaller last group: the previous group's other slots */
                    for (int h2 = g; h2 < G; h2++) {
                        ad_spin(&A->upcnt[h2], gi * nuj);
                        outl[h2] = mbh_dma_2d(y + (h0 - G + h2) * yhs, A->hb[h2] + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
                    }
            }
            for (int cq = 0; cq < nqt; cq++) {
                if (!sp) {
                    uint64_t w0 = mbh_qt();
                    while (!atomic_load(&ac[h].maxdone[cq])) { MBH_SPIN(); }
                    tw2 += mbh_qt() - w0;
                    hmx_bias(hb + L.B2s + (size_t)cq * 256);
                }
                for (int rk = 0; rk < nkt; rk++)
                    hmx_tile(hb + L.Ka + (size_t)rk * kc * T16, hb + L.Qw + (size_t)cq * kc * T16, kc, hb + L.P + ((size_t)cq * nkt + rk) * T16);
                MBH_SYNCHT();
                atomic_store(&ac[h].ready, cq + 1);
            }
            atomic_store(&A->p2gen[h], gi + 1);
            if (h < g1) { mbh_dma_wait(inl[h]); atomic_store(&A->dmagen[h], gi + 2); }
        }
        for (int h = g; h < g1; h++) { mbh_dma_wait(inl[h]); atomic_store(&A->dmagen[h], gi + 2); }
        uint64_t a2 = mbh_qt();
        const uint32_t vcur = (gi & 1) ? A->vab : 0;
        for (int h = 0; h < g; h++) {
            uint8_t *hb = A->hb[h];
            if (r4tail && gi == ng - 1)                          /* r4-clip: unpacked heads of the last group go out now */
                for (int h2 = 0; h2 < h; h2++)
                    if (!oiss[h2] && atomic_load(&A->upcnt[h2]) >= ng * nuj) {
                        last = mbh_dma_2d(y + (h0 + h2) * yhs, A->hb[h2] + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
                        oiss[h2] = 1;
                    }
            mbh_dma_wait(outl[h]);                               /* Os of slot h drained before unpack (gi, h) */
            {
                uint64_t w0 = mbh_qt();
                ad_spin(&A->pvcnt[h], gi + 1);                   /* V^T tiles of (gi, h) */
                tw3 += mbh_qt() - w0;
            }
            for (int cq = 0; cq < nqt; cq++) {
                uint64_t w0 = mbh_qt();
                while (!atomic_load(&A->smd[gi & 1][h][cq])) { MBH_SPIN(); }
                tw3 += mbh_qt() - w0;
                hmx_bias(hb + L.B3s + (size_t)cq * 256);
                for (int dt = 0; dt < ndt; dt++)
                    hmx_tile(hb + L.Va + vcur + (size_t)dt * nkt * T16, hb + L.P + (size_t)cq * nkt * T16, nkt, hb + L.Oa + ((size_t)dt * nqt + cq) * T16);
                MBH_SYNCHT();
                atomic_store(&A->p3seq[h], gi * nqt + cq + 1);
            }
        }
        uint64_t a3 = mbh_qt();
        tp1 += a1 - a0; tp2 += a2 - a1; tp3 += a3 - a2;
    }
    {
        const int gi = ng - 1, h0 = gi * G, g = BH - h0 < G ? BH - h0 : G;
        uint64_t w0 = mbh_qt();
        twe = w0 - t0;
        for (int h = 0; h < g; h++) {
            if (oiss[h]) continue;
            ad_spin(&A->upcnt[h], ng * nuj);
            last = mbh_dma_2d(y + (h0 + h) * yhs, A->hb[h] + L.Os, (uint32_t)D * 2, (uint32_t)Sq, yrs * 2, (uint32_t)Dp * 2);
        }
        mbh_join(ad_task, A);
        mbh_dma_wait(last);
        g_astat[3] += mbh_qt() - w0;
    }
    /* profiling (attn16d): 16 = setup + first DMA, 17 = P1 + P2 phases, 18 = executor waits, 19 = P3 phase + tail;
     * 0..4 worker busy per job type (max, softmax, prep keys, prep q/v, unpack) */
    (void)tw;
    g_astat[0] += tw1; g_astat[1] += tw2; g_astat[2] += tw3;     /* executor waits: prep / max + unpack / softmax */
    for (int t = 0; t < 5; t++) g_lstat[t] += A->busy[t];
    g_lstat[3] += A->busy[AD_PV];
    g_lstat[5] += tp1; g_lstat[6] += tp2; g_lstat[7] += tp3; g_lstat[8] += twe;
    g_r4old = 1;
    return 0;
}
