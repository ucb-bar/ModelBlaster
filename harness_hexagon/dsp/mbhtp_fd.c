/* FastDepth NHWC binary16 plan variant (opt-in, htp-qnn252-fd): DSP kinds 56..63.
 *
 * MBH_FDW (56): depthwise conv2d, NHWC binary16, K = 3 / 5, stride 1 / 2, bias, act (relu / relu6), on HVX in binary16
 * (bounded error; the K_FD reference sums in fp32, src/htp_fd.c).
 *   ip[0] C, ip[1] IH, ip[2] IW (input tensor), ip[3] OH, ip[4] OW, ip[5] K, ip[6] S, ip[7] P, ip[8] u, ip[9] act,
 *   ip[10] debug bits (1 no compute, 2 no output DMA), ip[11] 1 = separate vmpy / vadd (else vmpyacc);
 *   in0 x [IH*IW][C]; out0 y [OH*OW][C]; w: [ncv][nwv][64] binary16, bank: bias [ncv][64].
 *   u = 2 (nearest x2 upsample of the input before a K = 5, P = 2, S = 1 conv): the conv over the upsampled input is a
 *   3 x 3 conv over the input with one of four merged weight sets per output parity (py, px) (host-merged in fp32,
 *   rounded to binary16 once: nwv = 4 x 9): 9 instead of 25 products per output, the upsampled tensor never exists.
 * VTCM: input rows in a ring of padded slots [(IW + 2 Pi) pixels][Cp lanes] (Cp = 64 ncv, Pi = P, or 1 for u = 2; pad
 * pixels / lanes zero), filled by UDMA one band ahead; output bands [R rows][OW][Cp] double-buffered, UDMA'd out (C lanes
 * per pixel). Work unit = (output row of the band, 64-channel vector), four output pixels per step. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

typedef struct {
    const uint8_t *wv, *bv;               /* VTCM weights [ncv][nwv][128 B], bias [ncv][128 B] */
    const uint8_t *zrow, *slots;
    uint8_t *ob;
    uint32_t sbytes, ps;                  /* slot bytes, pixel stride (Cp * 2) */
    int NS, IH, P, OW, ncv, nwv, y0, R, nunits;
    void (*ufn)(const void *c, int r, int cv);
    uint8_t *tiles;                       /* MBH_FDWP: outputs go straight into HMX activation tiles [rt][kt] (NULL: ob) */
    int kt;
    uint32_t ips;                         /* input pixel stride in the slots (ps, or C * 2: compact rows, unaligned loads) */
    atomic_int next;
} fdw_ctx;
#define T16 2048u
/* store four consecutive output pixels (band pixel index q, 64-channel vector cv): ob rows, or HMX activation tiles
 * (element (r, c) at half (r / 2) 64 + 2 c + r % 2: a pixel pair is one vshuff, q even) */
static inline __attribute__((always_inline)) void fd_st2(const fdw_ctx *c, uint8_t *o, int q, int cv, HVX_Vector a0, HVX_Vector a1)
{
    if (c->tiles) {
        uint8_t *t = c->tiles + ((size_t)(q >> 5) * c->kt + 2 * cv) * T16 + ((q & 31) >> 1) * 128;
        const HVX_VectorPair d = Q6_W_vshuff_VVR(a1, a0, -2);
        vst(t, Q6_V_lo_W(d));
        vst(t + T16, Q6_V_hi_W(d));
    } else {
        vst(o, a0);
        vst(o + c->ps, a1);
    }
}
static inline __attribute__((always_inline)) void fd_st4(const fdw_ctx *c, uint8_t *o, int q, int cv, HVX_Vector a0, HVX_Vector a1,
                                                         HVX_Vector a2, HVX_Vector a3)
{
    fd_st2(c, o, q, cv, a0, a1);
    fd_st2(c, o + 2 * c->ps, q + 2, cv, a2, a3);
}

static inline const uint8_t *fd_row(const fdw_ctx *c, int iy)
{
    if (iy < 0 || iy >= c->IH) return c->zrow;
    return c->slots + (size_t)(iy % c->NS) * c->sbytes;
}

static inline __attribute__((always_inline)) HVX_Vector fd_act(HVX_Vector a, const int ACT)
{
    if (ACT >= 1) a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vzero());           /* max(x, +0): -0 / NaN cases aside = relu */
    if (ACT == 2) a = Q6_Vhf_vmin_VhfVhf(a, Q6_Vh_vsplat_R(0x4600));
    return a;
}
#define FMA(A, V, W) (ACC ? Q6_Vhf_vmpyacc_VhfVhfVhf(A, V, W) : hadd(A, hmul(V, W)))

#define LDV(p) (CPT ? *(const HVX_UVector *)(p) : vld(p))
static inline __attribute__((always_inline)) void fd_unit(const fdw_ctx *c, int r, int cv, const int K, const int S, const int ACT,
                                                          const int ACC, const int CPT)
{
    const int oy = c->y0 + r;
    const uint32_t ps = c->ps, ips = CPT ? c->ips : c->ps;
    const uint8_t *rp[5];
#pragma clang loop unroll(full)
    for (int kh = 0; kh < K; kh++) rp[kh] = fd_row(c, oy * S - c->P + kh) + (size_t)cv * 128;
    const HVX_Vector *w = (const HVX_Vector *)(c->wv + (size_t)cv * c->nwv * 128);
    const HVX_Vector b = vld(c->bv + (size_t)cv * 128);
    uint8_t *o = c->ob + ((size_t)r * c->OW) * ps + (size_t)cv * 128;
    const int OW = c->OW;
    int x = 0;
    for (; x + 4 <= OW; x += 4) {
        HVX_Vector a0 = b, a1 = b, a2 = b, a3 = b;
#pragma clang loop unroll(full)
        for (int kh = 0; kh < K; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * S * ips;
            HVX_Vector v[12];
#pragma clang loop unroll(full)
            for (int j = 0; j < K + 3 * S; j++) v[j] = LDV(p + (size_t)j * ips);
#pragma clang loop unroll(full)
            for (int kw = 0; kw < K; kw++) {
                const HVX_Vector wk = w[kh * K + kw];
                a0 = FMA(a0, v[kw], wk);
                a1 = FMA(a1, v[kw + S], wk);
                a2 = FMA(a2, v[kw + 2 * S], wk);
                a3 = FMA(a3, v[kw + 3 * S], wk);
            }
        }
        fd_st4(c, o + (size_t)x * ps, r * OW + x, cv, fd_act(a0, ACT), fd_act(a1, ACT), fd_act(a2, ACT), fd_act(a3, ACT));
    }
    if (c->tiles)                                       /* tiles: OW even, pairs */
        for (; x + 2 <= OW; x += 2) {
            HVX_Vector a0 = b, a1 = b;
#pragma clang loop unroll(full)
            for (int kh = 0; kh < K; kh++) {
                const uint8_t *p = rp[kh] + (size_t)x * S * ips;
#pragma clang loop unroll(full)
                for (int kw = 0; kw < K; kw++) {
                    a0 = FMA(a0, LDV(p + (size_t)kw * ips), w[kh * K + kw]);
                    a1 = FMA(a1, LDV(p + (size_t)(kw + S) * ips), w[kh * K + kw]);
                }
            }
            fd_st2(c, o + (size_t)x * ps, r * OW + x, cv, fd_act(a0, ACT), fd_act(a1, ACT));
        }
    for (; x < OW; x++) {
        HVX_Vector a0 = b;
#pragma clang loop unroll(full)
        for (int kh = 0; kh < K; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * S * ips;
#pragma clang loop unroll(full)
            for (int kw = 0; kw < K; kw++) a0 = FMA(a0, LDV(p + (size_t)kw * ips), w[kh * K + kw]);
        }
        vst(o + (size_t)x * ps, fd_act(a0, ACT));
    }
}

/* u = 2: output row y = 2n + py reads input rows n - 1 .. n + 1; input pixel m gives outputs 2m (px 0) and 2m + 1 (px 1)
 * from input columns m - 1 .. m + 1 (slot pixels m .. m + 2); weight set [py][px][3][3] */
static inline __attribute__((always_inline)) void fd_unit_up(const fdw_ctx *c, int r, int cv, const int ACT, const int ACC)
{
    const int oy = c->y0 + r, n = oy >> 1, py = oy & 1;
    const uint32_t ps = c->ps;
    const uint8_t *rp[3];
#pragma clang loop unroll(full)
    for (int a = 0; a < 3; a++) rp[a] = fd_row(c, n - 1 + a) + (size_t)cv * 128;
    const HVX_Vector *w0 = (const HVX_Vector *)(c->wv + ((size_t)cv * 36 + py * 18) * 128), *w1 = w0 + 9;
    const HVX_Vector b = vld(c->bv + (size_t)cv * 128);
    uint8_t *o = c->ob + ((size_t)r * c->OW) * ps + (size_t)cv * 128;
    const int IW = c->OW >> 1;
    int m = 0;
    for (; m + 2 <= IW; m += 2) {
        HVX_Vector a0 = b, a1 = b, a2 = b, a3 = b;
#pragma clang loop unroll(full)
        for (int a = 0; a < 3; a++) {
            const uint8_t *p = rp[a] + (size_t)m * ps;
            const HVX_Vector v0 = vld(p), v1 = vld(p + ps), v2 = vld(p + 2 * ps), v3 = vld(p + 3 * ps);
            const HVX_Vector e0 = w0[a * 3], e1 = w0[a * 3 + 1], e2 = w0[a * 3 + 2];
            const HVX_Vector f0 = w1[a * 3], f1 = w1[a * 3 + 1], f2 = w1[a * 3 + 2];
            a0 = FMA(a0, v0, e0); a0 = FMA(a0, v1, e1); a0 = FMA(a0, v2, e2);
            a1 = FMA(a1, v0, f0); a1 = FMA(a1, v1, f1); a1 = FMA(a1, v2, f2);
            a2 = FMA(a2, v1, e0); a2 = FMA(a2, v2, e1); a2 = FMA(a2, v3, e2);
            a3 = FMA(a3, v1, f0); a3 = FMA(a3, v2, f1); a3 = FMA(a3, v3, f2);
        }
        fd_st4(c, o + (size_t)(2 * m) * ps, r * c->OW + 2 * m, cv, fd_act(a0, ACT), fd_act(a1, ACT), fd_act(a2, ACT), fd_act(a3, ACT));
    }
    for (; m < IW; m++) {
        HVX_Vector a0 = b, a1 = b;
#pragma clang loop unroll(full)
        for (int a = 0; a < 3; a++) {
            const uint8_t *p = rp[a] + (size_t)m * ps;
            const HVX_Vector v0 = vld(p), v1 = vld(p + ps), v2 = vld(p + 2 * ps);
            a0 = FMA(a0, v0, w0[a * 3]); a0 = FMA(a0, v1, w0[a * 3 + 1]); a0 = FMA(a0, v2, w0[a * 3 + 2]);
            a1 = FMA(a1, v0, w1[a * 3]); a1 = FMA(a1, v1, w1[a * 3 + 1]); a1 = FMA(a1, v2, w1[a * 3 + 2]);
        }
        fd_st2(c, o + (size_t)(2 * m) * ps, r * c->OW + 2 * m, cv, fd_act(a0, ACT), fd_act(a1, ACT));
    }
}

#define FD_UNIT(NAME, K, S, ACT, ACC)                                                               \
    static void NAME(const void *vc, int r, int cv)                                                 \
    {                                                                                               \
        if (K == 0) fd_unit_up(vc, r, cv, ACT, ACC);                                                \
        else fd_unit(vc, r, cv, K, S, ACT, ACC, 0);                                                 \
    }
#define FD_SET(A)                                                                                   \
    FD_UNIT(fd_t31##A, 3, 1, A, 1) FD_UNIT(fd_t32##A, 3, 2, A, 1) FD_UNIT(fd_t51##A, 5, 1, A, 1)   \
    FD_UNIT(fd_t52##A, 5, 2, A, 1) FD_UNIT(fd_tu##A, 0, 1, A, 1)                                    \
    FD_UNIT(fd_s31##A, 3, 1, A, 0) FD_UNIT(fd_s32##A, 3, 2, A, 0) FD_UNIT(fd_s51##A, 5, 1, A, 0)   \
    FD_UNIT(fd_s52##A, 5, 2, A, 0) FD_UNIT(fd_su##A, 0, 1, A, 0)
FD_SET(0) FD_SET(1) FD_SET(2)
typedef void (*fdu_fn)(const void *c, int r, int cv);
#define FD_UNITC(NAME, S, ACT) static void NAME(const void *vc, int r, int cv) { fd_unit(vc, r, cv, 3, S, ACT, 0, 1); }
FD_UNITC(fd_c10, 1, 0) FD_UNITC(fd_c11, 1, 1) FD_UNITC(fd_c12, 1, 2) FD_UNITC(fd_c20, 2, 0) FD_UNITC(fd_c21, 2, 1) FD_UNITC(fd_c22, 2, 2)
static fdu_fn const g_fd_units_c[2][3] = {{fd_c10, fd_c11, fd_c12}, {fd_c20, fd_c21, fd_c22}};   /* K 3, compact input rows */
/* [acc 0 / 1][kernel: 3s1 3s2 5s1 5s2 up][act] */
static fdu_fn const g_fd_units[2][5][3] = {
    {{fd_s310, fd_s311, fd_s312}, {fd_s320, fd_s321, fd_s322}, {fd_s510, fd_s511, fd_s512}, {fd_s520, fd_s521, fd_s522}, {fd_su0, fd_su1, fd_su2}},
    {{fd_t310, fd_t311, fd_t312}, {fd_t320, fd_t321, fd_t322}, {fd_t510, fd_t511, fd_t512}, {fd_t520, fd_t521, fd_t522}, {fd_tu0, fd_tu1, fd_tu2}}};
static void fd_task(void *vc, int wk, int nw)
{
    (void)wk; (void)nw;
    fdw_ctx *c = vc;
    for (;;) {
        const int u0 = atomic_fetch_add(&c->next, 1);
        if (u0 >= c->nunits) break;
        const int r = u0 / c->ncv;
        c->ufn(c, r, u0 - r * c->ncv);
    }
}

uint64_t g_fdstat[4];                    /* qtimer ticks: 0 compute, 1 input wait, 2 calls */

static int fdw_op(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[0], IH = op->ip[1], IW = op->ip[2], OH = op->ip[3], OW = op->ip[4], K = op->ip[5], S = op->ip[6],
              P0 = op->ip[7], u = op->ip[8], act = op->ip[9];
    if ((K != 3 && K != 5) || (S != 1 && S != 2) || (u != 1 && u != 2) || act < 0 || act > 2) return AEE_EBADPARM;
    if (u == 2 && (K != 5 || P0 != 2 || S != 1 || OH != 2 * IH || OW != 2 * IW)) return AEE_EBADPARM;
    const int up = u == 2, P = up ? 1 : P0, KE = up ? 3 : K, SE = up ? 1 : S;   /* input-row geometry */
    const int ncv = (C + 63) / 64, Cp = ncv * 64, nwv = up ? 36 : K * K;
    const uint32_t ps = (uint32_t)Cp * 2, sbytes = (uint32_t)(IW + 2 * P) * ps, obrow = (uint32_t)OW * ps;
    const uint32_t wbytes = (uint32_t)ncv * (nwv + 1) * 128;
    /* band rows R: output buffer ~512 KB, everything in VTCM */
    int R = (int)((512u << 10) / obrow);
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    if (up) R = (R + 1) & ~1;
    int NS = 0;
    uint32_t need = 0;
    for (;;) {
        NS = up ? R + 5 : (2 * R - 1) * S + K + 2;
        if (NS > IH) NS = IH;
        need = al(wbytes, 2048) + al(sbytes, 2048) + (uint32_t)NS * sbytes + 2 * al((uint32_t)R * obrow, 2048) + 4096;
        if (need <= g_vtcm_size || R <= 2) break;
        R = up ? ((R / 2 + 1) & ~1) : (R + 1) / 2;
    }
    if (need > g_vtcm_size) return AEE_ENOMEMORY;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *wv = V + off; off = al(off + wbytes, 2048);
    uint8_t *zrow = V + off; off = al(off + sbytes, 2048);
    uint8_t *slots = V + off; off = al(off + (uint32_t)NS * sbytes, 2048);
    uint8_t *ob[2];
    ob[0] = V + off; off = al(off + (uint32_t)R * obrow, 2048);
    ob[1] = V + off; off = al(off + (uint32_t)R * obrow, 2048);
    int wl = mbh_dma_1d(wv, base + op->w, wbytes);
    /* zero: the zero row, every slot's pad pixels (and lanes past C when C < Cp: the whole slot) */
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0; i < sbytes; i += 128) vst(zrow + i, z);
    if (C != Cp) {
        for (uint32_t i = 0; i < (uint32_t)NS * sbytes; i += 128) vst(slots + i, z);
    } else if (P) {
        for (int s = 0; s < NS; s++) {
            uint8_t *sp = slots + (size_t)s * sbytes;
            for (uint32_t i = 0; i < (uint32_t)P * ps; i += 128) { vst(sp + i, z); vst(sp + sbytes - (uint32_t)P * ps + i, z); }
        }
    }
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    const uint32_t xrow = (uint32_t)IW * C * 2;
    int loaded = 0;                                  /* input rows issued so far (in order) */
    /* last input row of band b */
    #define HI(b) ({ const int _y = ((b) * R + R - 1) < OH ? ((b) * R + R - 1) : OH - 1;                         \
                     int _h = up ? (_y >> 1) + 1 : _y * SE - P + KE - 1; _h >= IH ? IH - 1 : _h; })
    #define ISSUE(hi) ({ int _l = -1;                                                                               \
        for (; loaded <= (hi); loaded++) {                                                                          \
            uint8_t *d = slots + (size_t)(loaded % NS) * sbytes + (uint32_t)P * ps;                                  \
            const uint8_t *s = X + (size_t)loaded * xrow;                                                           \
            _l = C == Cp ? mbh_dma_1d(d, s, xrow) : mbh_dma_2d(d, s, (uint32_t)C * 2, (uint32_t)IW, ps, (uint32_t)C * 2); \
        } _l; })
    const int nb = (OH + R - 1) / R;
    int insl[2] = {-1, -1}, odma[2] = {-1, -1};
    insl[0] = ISSUE(HI(0));
    mbh_dma_wait(wl);
    const fdu_fn ufn = g_fd_units[op->ip[11] ? 0 : 1][up ? 4 : (K == 5) * 2 + (S == 2)][act];
    const int nw = mbh_nworkers();
    g_fdstat[2]++;
    for (int b = 0; b < nb; b++) {
        uint64_t t0 = mbh_qt();
        if (insl[b & 1] >= 0) mbh_dma_wait(insl[b & 1]);
        if (odma[b & 1] >= 0) mbh_dma_wait(odma[b & 1]);
        insl[(b + 1) & 1] = b + 1 < nb ? ISSUE(HI(b + 1)) : -1;
        uint64_t t1 = mbh_qt();
        g_fdstat[1] += t1 - t0;
        const int y0 = b * R, rows = OH - y0 < R ? OH - y0 : R;
        fdw_ctx c = {wv, wv + (size_t)ncv * nwv * 128, zrow, slots, ob[b & 1], sbytes, ps, NS, IH, P, OW, ncv, nwv, y0, rows, rows * ncv, ufn};
        atomic_store(&c.next, 0);
        if (!(op->ip[10] & 1)) mbh_parallel(fd_task, &c, nw);
        g_fdstat[0] += mbh_qt() - t1;
        uint8_t *yd = Y + (size_t)y0 * OW * C * 2;
        if (op->ip[10] & 2) odma[b & 1] = -1;
        else if (C == Cp) odma[b & 1] = mbh_dma_1d(yd, ob[b & 1], (uint32_t)rows * obrow);
        else odma[b & 1] = mbh_dma_2d(yd, ob[b & 1], (uint32_t)C * 2, (uint32_t)(rows * OW), (uint32_t)C * 2, ps);
    }
    #undef HI
    #undef ISSUE
    mbh_dma_drain();
    return 0;
}


/* ---------------- MBH_FDH (57): 1x1 conv with one output channel over NHWC rows of K = 32 (the head) ----------------
 * y[p] = RN16(b + sum_c x[p][c] w[c]): two pixels per vector, binary16 products, a 5-level vdeal / add tree (pairwise
 * sums in binary16) that leaves 64 pixels in order in one vector. ip[0] P, ip[1] K (32); in0 x [P][32]; out0 y [P];
 * w: 64 halves (w twice), then the bias half. */
typedef struct { const uint8_t *xs; uint8_t *ys; HVX_Vector wv, bv; int ngrp; atomic_int next; } fdh_ctx;
static void fdh_task(void *vc, int wk, int nw)
{
    (void)wk; (void)nw;
    fdh_ctx *c = vc;
    for (;;) {
        const int gi = atomic_fetch_add(&c->next, 1);
        if (gi >= c->ngrp) break;
        const uint8_t *x = c->xs + (size_t)gi * 64 * 64;
        HVX_Vector t[32];
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) t[i] = hmul(vld(x + 128 * i), c->wv);
#pragma clang loop unroll(full)
        for (int n = 16; n >= 1; n >>= 1)
#pragma clang loop unroll(full)
            for (int i = 0; i < n; i++) {
                const HVX_VectorPair d = Q6_W_vdeal_VVR(t[2 * i + 1], t[2 * i], -2);
                t[i] = hadd(Q6_V_lo_W(d), Q6_V_hi_W(d));
            }
        vst(c->ys + (size_t)gi * 128, hadd(t[0], c->bv));
    }
}
static int fdh_op(const mbh_op *op, uint8_t *base)
{
    const int Pn = op->ip[0], K = op->ip[1];
    if (K != 32) return AEE_EBADPARM;
    const int CHP = 4096;                                  /* pixels per chunk: 256 KB in, 8 KB out */
    uint8_t *V = g_vtcm;
    uint8_t *xs[2] = {V, V + CHP * 64}, *ys[2] = {V + 2 * CHP * 64, V + 2 * CHP * 64 + CHP * 2};
    uint8_t *wb = V + 2 * CHP * 64 + 2 * CHP * 2;
    mbh_dma_wait(mbh_dma_1d(wb, base + op->w, 256));
    const HVX_Vector wv = vld(wb), bv = Q6_Vh_vsplat_R(*(const uint16_t *)(wb + 128));
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    const int nch = (Pn + CHP - 1) / CHP;
    int sl[2] = {-1, -1}, od[2] = {-1, -1};
    sl[0] = mbh_dma_1d(xs[0], X, (uint32_t)(Pn < CHP ? Pn : CHP) * 64);
    const int nw = mbh_nworkers();
    for (int c = 0; c < nch; c++) {
        const int p0 = c * CHP, np = Pn - p0 < CHP ? Pn - p0 : CHP, b = c & 1;
        mbh_dma_wait(sl[b]);
        if (od[b] >= 0) mbh_dma_wait(od[b]);
        if (c + 1 < nch) {
            const int p1 = p0 + CHP, n1 = Pn - p1 < CHP ? Pn - p1 : CHP;
            sl[b ^ 1] = mbh_dma_1d(xs[b ^ 1], X + (size_t)p1 * 64, (uint32_t)n1 * 64);
        }
        fdh_ctx cx = {xs[b], ys[b], wv, bv, (np + 63) / 64};
        atomic_store(&cx.next, 0);
        mbh_parallel(fdh_task, &cx, nw);
        od[b] = mbh_dma_1d(Y + (size_t)p0 * 2, ys[b], (uint32_t)np * 2);
    }
    mbh_dma_drain();
    return 0;
}

/* ---------------- MBH_FDWP (58): depthwise conv (MBH_FDW) -> 1x1 conv (the fp16 HMX linear) fused in VTCM ----------------
 * The depthwise output band (rows x OW pixels of Cp lanes) is packed into HMX activation tiles and multiplied by the
 * pointwise weights (resident, the LIN16 op's tiles / bias banks) without leaving VTCM; epilogue: act (relu / relu6),
 * optional residual addend rows, optional head (1x1 conv to one channel, MBH_FDH arithmetic) in place of the output.
 *   ip[0..11] as MBH_FDW; ip[12] / ip[13] = arena offsets of the depthwise weights / bias; ip[14] head (0/1), ip[15]
 *   head weights (64 halves + bias half); ip[16] pointwise act; N, kt, nt, w, bank = the pointwise LIN16's; flags
 *   MBH_F_ADD + in2 = addend [OH*OW][N]; out0 = pointwise (or head) output. */
static inline void fd_hmx_bias(const void *b) { __asm__ volatile("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)b) : "memory"); }
static inline void fd_hmx_tile(const uint8_t *A, const uint8_t *W, int n, uint8_t *O)
{
    __asm__ volatile("mxclracc.hf\n" ::: "memory");
    for (int k = 0; k < n; k += 32) {
        const int m = n - k < 32 ? n - k : 32;
        const uint32_t rng = 2048u * (uint32_t)m - 1;
        __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(rng),
                         "r"(A + (size_t)k * T16), "r"(W + (size_t)k * T16) : "memory");
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
}
typedef struct { const uint8_t *src; uint32_t sstr; uint8_t *tiles; int kt, npair, nseg; atomic_int next; } fdpk_ctx;
static void fdpk_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdpk_ctx *p = vc;
    for (;;) {
        const int k = atomic_fetch_add(&p->next, 8);
        if (k >= p->npair) break;
        const int ke = k + 8 < p->npair ? k + 8 : p->npair;
        for (int pr = k; pr < ke; pr++) {
            const uint8_t *r0 = p->src + (size_t)(2 * pr) * p->sstr, *r1 = r0 + p->sstr;
            uint8_t *d = p->tiles + (size_t)(pr >> 4) * p->kt * T16 + (pr & 15) * 128;
            for (int s = 0; s < p->nseg; s++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(vld(r1 + 128 * s), vld(r0 + 128 * s), -2);
                vst(d + (size_t)(2 * s) * T16, Q6_V_lo_W(q));
                vst(d + (size_t)(2 * s + 1) * T16, Q6_V_hi_W(q));
            }
        }
    }
}
typedef struct { const uint8_t *C; uint8_t *out; const uint8_t *add; int nt, npair, act; uint32_t ostr; HVX_Vector hw, hb; atomic_int next; const uint8_t *Cs;
                 int cmp; } fdep_ctx;      /* cmp: out / addend rows compact (ostr = N * 2 < nt * 64): masked unaligned stores */
/* store bytes [0, len) of v at p (any alignment, 1 <= len <= 128): two predicated aligned stores */
static inline __attribute__((always_inline)) void fd_stb(uint8_t *p, HVX_Vector v, int len)
{
    const int off = (int)((uintptr_t)p & 127);
    uint8_t *b = p - off;
    const HVX_Vector r = Q6_V_vror_VR(v, 128 - off);
    const int e = off + len;
    Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(e < 128 ? e : 128), Q6_Q_vsetq_R(off)), (HVX_Vector *)b, r);
    if (e > 128) Q6_vmem_QRIV(Q6_Q_vsetq_R(e - 128), (HVX_Vector *)(b + 128), r);
}
static inline __attribute__((always_inline)) HVX_Vector fdep_act(HVX_Vector h, const int act)
{
    if (act == 6) return Q6_Vhf_vmax_VhfVhf(h, Q6_V_vzero());
    if (act == 56) return Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(h, Q6_V_vzero()), Q6_Vh_vsplat_R(0x4600));
    return h;
}
static inline __attribute__((always_inline)) void fdep_rows(fdep_ctx *e, int k, const int ACT, const int ADD)
{
    /* ADD 1: + addend rows; ADD 2: + the skip GEMM's tiles Cs (same tile layout as C) */
    const int ncp = e->nt / 2;
    const int ke = k + 4 < e->npair ? k + 4 : e->npair;
    for (int rp = k; rp < ke; rp++) {
        const size_t to = (size_t)(rp >> 4) * e->nt * T16 + (rp & 15) * 128;
        const uint8_t *c = e->C + to, *cs = ADD == 2 ? e->Cs + to : NULL;
        uint8_t *o0 = e->out + (size_t)(2 * rp) * e->ostr, *o1 = o0 + e->ostr;
        const uint8_t *a0 = ADD == 1 ? e->add + (size_t)(2 * rp) * e->ostr : NULL, *a1 = ADD == 1 ? a0 + e->ostr : NULL;
        for (int cp = 0; cp < ncp; cp++, c += 2 * T16) {
            const HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            HVX_Vector y0 = fdep_act(Q6_V_lo_W(d), ACT), y1 = fdep_act(Q6_V_hi_W(d), ACT);
            if (ADD == 1) { y0 = hadd(y0, vld(a0 + cp * 128)); y1 = hadd(y1, vld(a1 + cp * 128)); }
            if (ADD == 2) {
                const HVX_VectorPair q = Q6_W_vdeal_VVR(vld(cs + T16), vld(cs), -2);
                cs += 2 * T16;
                y0 = hadd(y0, Q6_V_lo_W(q)); y1 = hadd(y1, Q6_V_hi_W(q));
            }
            vst(o0 + cp * 128, y0);
            vst(o1 + cp * 128, y1);
        }
    }
}
static void fdeph_grp(fdep_ctx *e, int gi);
/* epilogue unit: 4 row pairs, or (head) a group of 32 row pairs */
static void fdep_one(fdep_ctx *e, int unit, int head)
{
    if (head) { fdeph_grp(e, unit); return; }
    const int ad = e->Cs ? 2 : e->add != NULL, k = unit * 4;
    switch (e->act * 4 + ad) {
    case 24: fdep_rows(e, k, 6, 0); break;
    case 25: fdep_rows(e, k, 6, 1); break;
    case 26: fdep_rows(e, k, 6, 2); break;
    case 224: fdep_rows(e, k, 56, 0); break;
    case 225: fdep_rows(e, k, 56, 1); break;
    case 226: fdep_rows(e, k, 56, 2); break;
    case 1: fdep_rows(e, k, 0, 1); break;
    case 2: fdep_rows(e, k, 0, 2); break;
    default: fdep_rows(e, k, 0, 0); break;
    }
}
/* head epilogue: groups of 64 rows (32 row pairs) of N = 32 (nt = 2: columns 32..63 of the unpacked rows are padding):
 * per row pair one vector [row 2i: 32 ch | row 2i + 1: 32 ch], then the MBH_FDH product + tree */
static void fdeph_grp(fdep_ctx *e, int gi)
{
    const HVX_VectorPred lo64 = Q6_Q_vsetq_R(64);
    HVX_Vector t[32];
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) {
        const int rp = gi * 32 + i;
        const uint8_t *c = e->C + (size_t)(rp >> 4) * 2 * T16 + (rp & 15) * 128;
        const HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
        const HVX_Vector y0 = fdep_act(Q6_V_lo_W(d), 6), y1 = fdep_act(Q6_V_hi_W(d), 6);
        t[i] = hmul(Q6_V_vmux_QVV(lo64, y0, Q6_V_vror_VR(y1, 64)), e->hw);
    }
#pragma clang loop unroll(full)
    for (int n = 16; n >= 1; n >>= 1)
#pragma clang loop unroll(full)
        for (int i = 0; i < n; i++) {
            const HVX_VectorPair d = Q6_W_vdeal_VVR(t[2 * i + 1], t[2 * i], -2);
            t[i] = hadd(Q6_V_lo_W(d), Q6_V_hi_W(d));
        }
    vst(e->out + (size_t)gi * 128, hadd(t[0], e->hb));
}

extern uint64_t g_f16stat[8];
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);
uint64_t g_fdwpstat[6];                  /* 0 dw-only prologue, 1 pack, 2 hmx (executor), 3 join wait, 4 waits */
/* one worker job of the pipeline: depthwise units of band b + 1 (into tiles), then epilogue units of band b - 1 */
/* expand epilogue into the depthwise input slots: C tiles (pixel x Cp) of a chunk of expand rows -> act -> slot pixels */
typedef struct { const uint8_t *C; uint8_t *slots; uint32_t sbytes, ps; int P, IW, nt, act, p0, npair, pend; } fdes_ctx;   /* pend: pixels in the tensor */
static inline __attribute__((always_inline)) void fdes_rows(const fdes_ctx *e, int k, const int ACT)
{
    const int ncp = e->nt / 2, ke = k + 4 < e->npair ? k + 4 : e->npair;
    int p = e->p0 + 2 * k, row = p / e->IW, col = p - row * e->IW;
    for (int rp = k; rp < ke; rp++) {
        const uint8_t *c = e->C + (size_t)(rp >> 4) * e->nt * T16 + (rp & 15) * 128;
        uint8_t *o0 = e->slots + (size_t)row * e->sbytes + (size_t)(e->P + col) * e->ps;
        if (++col == e->IW) { col = 0; row++; }
        uint8_t *o1 = e->slots + (size_t)row * e->sbytes + (size_t)(e->P + col) * e->ps;
        const int last = e->p0 + 2 * rp + 1 >= e->pend;          /* odd pixel count: no second pixel */
        if (++col == e->IW) { col = 0; row++; }
        for (int cp = 0; cp < ncp; cp++, c += 2 * T16) {
            const HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            vst(o0 + cp * 128, fdep_act(Q6_V_lo_W(d), ACT));
            if (!last) vst(o1 + cp * 128, fdep_act(Q6_V_hi_W(d), ACT));
        }
    }
}
static void fdes_one(const fdes_ctx *e, int unit)
{
    switch (e->act) {
    case 56: fdes_rows(e, unit * 4, 56); break;
    case 6: fdes_rows(e, unit * 4, 6); break;
    default: fdes_rows(e, unit * 4, 0); break;
    }
}
typedef struct { fdw_ctx *dw; fdep_ctx *ep; int nd, ne, head; atomic_int next; fdpk_ctx *pk; int np; fdes_ctx *es; int nes; } fdcombo;
static void fdcombo_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdcombo *x = vc;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u < x->nd) {
            const int r = u / x->dw->ncv;
            x->dw->ufn(x->dw, r, u - r * x->dw->ncv);
        } else if (u < x->nd + x->ne) {
            fdep_one(x->ep, u - x->nd, x->head);
        } else if (u < x->nd + x->ne + x->np) {                   /* skip-input pack: 8 row pairs per unit */
            fdpk_ctx *p = x->pk;                                     /* compact rows of sstr bytes (= Ks * 2), any alignment */
            const int k = (u - x->nd - x->ne) * 8, ke = k + 8 < p->npair ? k + 8 : p->npair;
            const uint32_t rb = p->sstr;
            for (int pr = k; pr < ke; pr++) {
                const uint8_t *r0 = p->src + (size_t)(2 * pr) * rb, *r1 = r0 + rb;
                uint8_t *d = p->tiles + (size_t)(pr >> 4) * p->kt * T16 + (pr & 15) * 128;
                for (int sg = 0; sg < p->nseg; sg++) {
                    const int nb = (int)rb - 128 * sg;                 /* valid bytes of this 64-column segment */
                    const HVX_VectorPred q = Q6_Q_vsetq2_R(nb < 128 ? nb : 128);
                    const HVX_Vector a0 = Q6_V_vmux_QVV(q, *(const HVX_UVector *)(r0 + 128 * sg), Q6_V_vzero());
                    const HVX_Vector a1 = Q6_V_vmux_QVV(q, *(const HVX_UVector *)(r1 + 128 * sg), Q6_V_vzero());
                    HVX_VectorPair qq = Q6_W_vshuff_VVR(a1, a0, -2);
                    vst(d + (size_t)(2 * sg) * T16, Q6_V_lo_W(qq));
                    vst(d + (size_t)(2 * sg + 1) * T16, Q6_V_hi_W(qq));
                }
            }
        } else if (u < x->nd + x->ne + x->np + x->nes) {
            fdes_one(x->es, u - x->nd - x->ne - x->np);
        } else break;
    }
}
static int fdwp_op(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[0], IH = op->ip[1], IW = op->ip[2], OH = op->ip[3], OW = op->ip[4], K = op->ip[5], S = op->ip[6],
              P0 = op->ip[7], u = op->ip[8], act = op->ip[9];
    if ((K != 3 && K != 5) || (S != 1 && S != 2) || (u != 1 && u != 2) || act < 0 || act > 2) return AEE_EBADPARM;
    if (u == 2 && (K != 5 || P0 != 2 || S != 1 || OH != 2 * IH || OW != 2 * IW)) return AEE_EBADPARM;
    const int up = u == 2, P = up ? 1 : P0, KE = up ? 3 : K, SE = up ? 1 : S;
    const int ncv = (C + 63) / 64, Cp = ncv * 64, nwv = up ? 36 : K * K;
    const int N = op->N, kt = op->kt, nt = op->nt, pact = op->ip[16], head = op->ip[14], add = (op->flags & MBH_F_ADD) != 0;
    if (kt * 32 != Cp || (nt & 1) || nt * 32 < N || (head && (N != 32 || nt != 2 || pact != 6 || add))) return AEE_EBADPARM;
    const int direct = !(OW & 1) && !(op->ip[10] & 4);            /* depthwise stores straight into the tiles */
    /* fused skip projection (ip[17]): y = act(pw) + skip_in x Ws (a second HMX GEMM, K = ip[18], kt ip[19], tiles ip[20],
     * banks ip[21], skip input in1 [OH*OW][Ks]) */
    const int skip = op->ip[17], Ks = op->ip[18], kts = op->ip[19];
    if (skip && (add || head || (kts & 1) || kts * 32 < Ks)) return AEE_EBADPARM;
    const uint32_t ksb = (uint32_t)kts * 64, wsb = skip ? (uint32_t)nt * kts * T16 : 0;
    /* fused expand (ip[23] = act + 1): the depthwise input = act(x_e W_e + b_e), all IH rows computed into the slots first
     * (HMX, chunks of 256 rows, pack / epilogue pipelined); x_e = out1 [IH*IW][Ke], W_e tiles = out2, banks = cs,
     * ip[22] = Ke | kte << 16 (nte * 32 = Cp) */
    const int ex = op->ip[23] != 0, acte = op->ip[23] - 1, Ke = op->ip[22] & 0xffff, kte = op->ip[22] >> 16;
    if (ex && (up || (kte & 1) || kte * 32 < Ke)) return AEE_EBADPARM;
    const int nte = Cp / 32, Me = IH * IW, RCe = 256;
    const uint32_t exb = ex ? al((uint32_t)Me * Ke * 2 + 512, 2048) + al((uint32_t)nte * kte * T16, 2048) + al((uint32_t)nte * 256, 2048) +
                              2 * al((uint32_t)RCe * kte * 64, 2048) + 2 * al((uint32_t)RCe * nte * 64, 2048) : 0;
    const int cpt = C != Cp && direct && K == 3 && !up && !ex && !(op->ip[10] & 64);  /* compact input rows (1D DMA, unaligned loads) */
    const uint32_t ps = (uint32_t)Cp * 2, ips = cpt ? (uint32_t)C * 2 : ps;
    const uint32_t sbytes = cpt ? al((uint32_t)(IW + 2 * P) * ips + 256, 128) : (uint32_t)(IW + 2 * P) * ps;
    const uint32_t wbytes = (uint32_t)ncv * (nwv + 1) * 128, pwb = (uint32_t)nt * kt * T16, nrow = (uint32_t)N * 2, ostr = (uint32_t)nt * 64;
    const int cmpo = 0;          /* compact output / addend rows: measured slower (masked stores cost HVX time, 2026-11-29) */
    /* per output pixel: [ob (Cp)] + tiles x2 (Cp) + C x2 (nt*32) + out x2 + addend x2 */
    const uint32_t perpx = (direct ? 0 : ps) + 2 * ps + 2 * (uint32_t)nt * 64 + (head ? 4 : 2 * ostr) + (add ? 2 * ostr : 0) +
                           (skip ? 4 * ksb + 2 * (uint32_t)nt * 64 : 0);
    const uint32_t fixed = al(wbytes, 2048) + al(sbytes, 2048) + al(pwb, 2048) + 2 * al((uint32_t)nt * 256, 2048) + 256 + al(wsb, 2048) + 16 * 4096 + exb;
    if (fixed > g_vtcm_size) return AEE_ENOMEMORY;
    int R = (int)((768u << 10) / (perpx * (uint32_t)OW));
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    if (up) R = (R + 1) & ~1;
    int NS = 0;
    uint32_t need = 0;
    for (;;) {
        NS = up ? R + 5 : (2 * R - 1) * S + K + 2;
        if (NS > IH || ex) NS = IH;
        const uint32_t mb = (uint32_t)((R * OW + 63) & ~63);
        need = fixed + (uint32_t)NS * sbytes + mb * perpx + 12 * 2048;
        if (need <= g_vtcm_size || R <= 2) break;
        R = up ? ((R / 2 + 1) & ~1) : (R + 1) / 2;
    }
    if (need > g_vtcm_size) return AEE_ENOMEMORY;
    const uint32_t MBp = (uint32_t)((R * OW + 63) & ~63);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *wv = V + off; off = al(off + wbytes, 2048);
    uint8_t *zrow = V + off; off = al(off + sbytes, 2048);
    uint8_t *slots = V + off; off = al(off + (uint32_t)NS * sbytes, 2048);
    uint8_t *Wr = V + off; off = al(off + pwb, 2048);
    uint8_t *banks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
    uint8_t *hwv = V + off; off = al(off + 256, 2048);
    uint8_t *obv = NULL;
    if (!direct) { obv = V + off; off = al(off + MBp * ps, 2048); }
    uint8_t *tiles[2], *Cb[2], *os[2], *ad[2] = {NULL, NULL};
    const uint32_t osz = head ? MBp * 2 : MBp * ostr;
    for (int j = 0; j < 2; j++) {
        tiles[j] = V + off; off = al(off + MBp * ps, 2048);
        Cb[j] = V + off; off = al(off + MBp * (uint32_t)nt * 64, 2048);
        os[j] = V + off; off = al(off + osz, 2048);
        if (add) { ad[j] = V + off; off = al(off + MBp * ostr, 2048); }
    }
    #define BROWS(b) (OH - (b) * R < R ? OH - (b) * R : R)
    uint8_t *sst[2] = {NULL, NULL}, *stl[2] = {NULL, NULL}, *Csb[2] = {NULL, NULL}, *Wsv = NULL, *bks = NULL;
    if (skip) {
        for (int j = 0; j < 2; j++) {
            sst[j] = V + off; off = al(off + (MBp + 2) * ksb, 2048);
            stl[j] = V + off; off = al(off + MBp * ksb, 2048);
            Csb[j] = V + off; off = al(off + MBp * (uint32_t)nt * 64, 2048);
        }
        Wsv = V + off; off = al(off + wsb, 2048);
        bks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
    }
    uint8_t *xe = NULL, *We = NULL, *bke = NULL, *te[2] = {NULL, NULL}, *ce[2] = {NULL, NULL};
    if (ex) {
        xe = V + off; off = al(off + (uint32_t)Me * Ke * 2 + 512, 2048);
        We = V + off; off = al(off + (uint32_t)nte * kte * T16, 2048);
        bke = V + off; off = al(off + (uint32_t)nte * 256, 2048);
        for (int j = 0; j < 2; j++) {
            te[j] = V + off; off = al(off + (uint32_t)RCe * kte * 64, 2048);
            ce[j] = V + off; off = al(off + (uint32_t)RCe * nte * 64, 2048);
        }
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    int xel = -1;
    if (ex) {
        mbh_dma_1d(We, base + op->out2, (uint32_t)nte * kte * T16);
        mbh_dma_1d(bke, base + op->cs, (uint32_t)nte * 256);
        xel = mbh_dma_1d(xe, base + op->out1, (uint32_t)Me * Ke * 2);
    }
    const uint8_t *SK = skip ? base + op->in1 : NULL;
    if (skip) {
        mbh_dma_1d(Wsv, base + op->ip[20], wsb);
        mbh_dma_1d(bks, base + op->ip[21], (uint32_t)nt * 256);
    }
    #define SKDMA(b) mbh_dma_1d(sst[(b) & 1], SK + (size_t)(b) * R * OW * Ks * 2, (uint32_t)(BROWS(b) * OW) * Ks * 2)
    mbh_dma_1d(wv, base + op->ip[12], (uint32_t)ncv * nwv * 128);
    mbh_dma_1d(wv + (size_t)ncv * nwv * 128, base + op->ip[13], (uint32_t)ncv * 128);
    mbh_dma_1d(Wr, base + op->w, pwb);
    mbh_dma_1d(banks, base + op->bank, (uint32_t)nt * 256);
    if (head) mbh_dma_1d(hwv, base + op->ip[15], 256);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0; i < sbytes; i += 128) vst(zrow + i, z);
    if (C != Cp) {
        for (uint32_t i = 0; i < (uint32_t)NS * sbytes; i += 128) vst(slots + i, z);
    } else if (P) {
        for (int s = 0; s < NS; s++) {
            uint8_t *sp = slots + (size_t)s * sbytes;
            for (uint32_t i = 0; i < (uint32_t)P * ps; i += 128) { vst(sp + i, z); vst(sp + sbytes - (uint32_t)P * ps + i, z); }
        }
    }
    const uint8_t *X = base + op->in0;
    const uint8_t *A = add ? base + op->in2 : NULL;
    uint8_t *Y = base + op->out0;
    const uint32_t xrow = (uint32_t)IW * C * 2;
    int loaded = 0;
    #define HI(b) ({ const int _y = ((b) * R + R - 1) < OH ? ((b) * R + R - 1) : OH - 1;                         \
                     int _h = up ? (_y >> 1) + 1 : _y * SE - P + KE - 1; _h >= IH ? IH - 1 : _h; })
    #define ISSUE(hi) ({ int _l = -1;                                                                               \
        for (; loaded <= (hi); loaded++) {                                                                          \
            uint8_t *d = slots + (size_t)(loaded % NS) * sbytes + (uint32_t)P * ips;                                 \
            const uint8_t *s = X + (size_t)loaded * xrow;                                                           \
            _l = C == Cp || cpt ? mbh_dma_1d(d, s, xrow) : mbh_dma_2d(d, s, (uint32_t)C * 2, (uint32_t)IW, ps, (uint32_t)C * 2); \
        } _l; })
    const int nb = (OH + R - 1) / R;
    int insl[3] = {-1, -1, -1}, odma[2] = {-1, -1}, adl[2] = {-1, -1}, skl[2] = {-1, -1};
    const int nw0 = mbh_nworkers();
    if (ex) {                                                    /* expand pre-phase: every input row into the slots */
        mbh_dma_wait(xel);
        const int nch = (Me + RCe - 1) / RCe;
        fdpk_ctx pk[2];
        fdes_ctx es[2];
        #define EXROWS(c) (Me - (c) * RCe < RCe ? Me - (c) * RCe : RCe)
        for (int c = -1; c <= nch; c++) {
            fdcombo cb = {NULL, NULL, 0, 0, 0};
            if (c + 1 < nch) {
                fdpk_ctx q = {xe + (size_t)(c + 1) * RCe * Ke * 2, (uint32_t)Ke * 2, te[(c + 1) & 1], kte, (EXROWS(c + 1) + 1) / 2, kte / 2};
                pk[(c + 1) & 1] = q;
                cb.pk = &pk[(c + 1) & 1]; cb.np = (q.npair + 7) / 8;
            }
            if (c >= 1) {
                fdes_ctx q = {ce[(c - 1) & 1], slots, sbytes, ps, P, IW, nte, acte, (c - 1) * RCe, (EXROWS(c - 1) + 1) / 2, Me};
                es[(c - 1) & 1] = q;
                cb.es = &es[(c - 1) & 1]; cb.nes = (q.npair + 3) / 4;
            }
            atomic_store(&cb.next, 0);
            if (cb.np + cb.nes) mbh_launch(fdcombo_task, &cb, nw0);
            if (c >= 0 && c < nch) {
                const int nrt = (EXROWS(c) + 31) / 32;
                for (int ct = 0; ct < nte; ct++) {
                    fd_hmx_bias(bke + (size_t)ct * 256);
                    for (int rt = 0; rt < nrt; rt++)
                        fd_hmx_tile(te[c & 1] + (size_t)rt * kte * T16, We + (size_t)ct * kte * T16, kte, ce[c & 1] + ((size_t)rt * nte + ct) * T16);
                }
                __asm__ volatile("syncht\n" ::: "memory");
            }
            if (cb.np + cb.nes) mbh_join(fdcombo_task, &cb);
        }
        #undef EXROWS
        loaded = IH;                                            /* nothing to DMA */
    }
    insl[0] = ISSUE(HI(0));
    mbh_dma_drain();
    HVX_Vector hw = z, hb = z;
    if (head) { hw = vld(hwv); hb = Q6_Vh_vsplat_R(*(const uint16_t *)(hwv + 128)); }
    const fdu_fn ufn = cpt ? g_fd_units_c[S == 2][act] : g_fd_units[op->ip[11] ? 0 : 1][up ? 4 : (K == 5) * 2 + (S == 2)][act];
    const int nw = mbh_nworkers();
    fdw_ctx dc[2];
    fdep_ctx ec[2];
    for (int j = 0; j < 2; j++) {
        fdw_ctx c = {wv, wv + (size_t)ncv * nwv * 128, zrow, slots, obv, sbytes, ps, NS, IH, P, OW, ncv, nwv, 0, 0, 0, ufn,
                     direct ? tiles[j] : NULL, kt, ips};
        dc[j] = c;
        fdep_ctx e = {Cb[j], os[j], add ? ad[j] : NULL, nt, 0, pact, cmpo ? nrow : ostr, hw, hb};
        e.cmp = cmpo;
        e.Cs = skip ? Csb[j] : NULL;
        ec[j] = e;
    }
    /* prologue: depthwise of band 0 (+ pack when not direct) */
    {
        const int rows = BROWS(0);
        dc[0].y0 = 0; dc[0].R = rows; dc[0].nunits = rows * ncv;
        atomic_store(&dc[0].next, 0);
        if (insl[0] >= 0) mbh_dma_wait(insl[0]);
        insl[1] = nb > 1 ? ISSUE(HI(1)) : -1;
        if (add) adl[0] = cmpo ? mbh_dma_1d(ad[0], A, nrow * (uint32_t)(rows * OW)) : mbh_dma_2d(ad[0], A, nrow, (uint32_t)(rows * OW), ostr, nrow);
        if (skip) { skl[0] = SKDMA(0); if (nb > 1) skl[1] = SKDMA(1); }
        uint64_t t0 = mbh_qt();
        mbh_parallel(fd_task, &dc[0], nw);
        if (skip) {
            mbh_dma_wait(skl[0]);
            fdpk_ctx pk = {sst[0], (uint32_t)Ks * 2, stl[0], kts, (rows * OW + 1) / 2, kts / 2};
            fdcombo c0 = {NULL, NULL, 0, 0, 0};
            c0.pk = &pk; c0.np = (pk.npair + 7) / 8;
            atomic_store(&c0.next, 0);
            mbh_parallel(fdcombo_task, &c0, nw);
        }
        if (!direct) {
            fdpk_ctx pk = {obv, ps, tiles[0], kt, (rows * OW + 1) / 2, ncv};
            atomic_store(&pk.next, 0);
            mbh_parallel(fdpk_task, &pk, nw);
        }
        g_fdwpstat[0] += mbh_qt() - t0;
    }
    for (int b = 0; b <= nb; b++) {
        /* HMX of band b (executor) while the workers run the depthwise of band b + 1 and the epilogue of band b - 1 */
        const int j = b & 1;
        fdcombo cb = {NULL, NULL, 0, 0, head};
        fdpk_ctx skp;
        if (b + 1 < nb) {
            const int rows = BROWS(b + 1);
            if (insl[(b + 1) % 3] >= 0) mbh_dma_wait(insl[(b + 1) % 3]);
            insl[(b + 2) % 3] = b + 2 < nb ? ISSUE(HI(b + 2)) : -1;
            fdw_ctx *d = &dc[j ^ 1];
            d->y0 = (b + 1) * R; d->R = rows; d->nunits = rows * ncv;
            if (direct && !(op->ip[10] & 16)) { cb.dw = d; cb.nd = d->nunits; }
            if (skip) {
                mbh_dma_wait(skl[(b + 1) & 1]);
                fdpk_ctx t = {sst[(b + 1) & 1], (uint32_t)Ks * 2, stl[(b + 1) & 1], kts, (rows * OW + 1) / 2, kts / 2};
                skp = t;
                cb.pk = &skp; cb.np = (skp.npair + 7) / 8;
            }
        }
        if (b >= 1) {
            const int rows = BROWS(b - 1), Mb = rows * OW;
            fdep_ctx *e = &ec[j ^ 1];
            e->npair = (Mb + 1) / 2;
            if (adl[j ^ 1] >= 0) mbh_dma_wait(adl[j ^ 1]);
            if (odma[j ^ 1] >= 0) mbh_dma_wait(odma[j ^ 1]);
            cb.ep = e;
            cb.ne = op->ip[10] & 32 ? 0 : head ? (e->npair + 31) / 32 : (e->npair + 3) / 4;
        }
        atomic_store(&cb.next, 0);
        if (cb.nd + cb.ne + cb.np) mbh_launch(fdcombo_task, &cb, nw);
        uint64_t t0 = mbh_qt();
        if (b < nb && !(op->ip[10] & 8)) {
            const int nrt = (BROWS(b) * OW + 31) / 32;
            for (int ct = 0; ct < nt; ct++) {
                fd_hmx_bias(banks + (size_t)ct * 256);
                for (int rt = 0; rt < nrt; rt++)
                    fd_hmx_tile(tiles[j] + (size_t)rt * kt * T16, Wr + (size_t)ct * kt * T16, kt, Cb[j] + ((size_t)rt * nt + ct) * T16);
            }
            if (skip)
                for (int ct = 0; ct < nt; ct++) {
                    fd_hmx_bias(bks + (size_t)ct * 256);
                    for (int rt = 0; rt < nrt; rt++)
                        fd_hmx_tile(stl[j] + (size_t)rt * kts * T16, Wsv + (size_t)ct * kts * T16, kts, Csb[j] + ((size_t)rt * nt + ct) * T16);
                }
            __asm__ volatile("syncht\n" ::: "memory");
        }
        uint64_t t1 = mbh_qt();
        if (cb.nd + cb.ne + cb.np) mbh_join(fdcombo_task, &cb);
        if (skip && b + 2 < nb) skl[b & 1] = SKDMA(b + 2);           /* staging b & 1 was packed in iteration b - 1 */
        uint64_t t2 = mbh_qt();
        if (!direct && b + 1 < nb) {                               /* ob path: depthwise + pack after the join */
            fdw_ctx *d = &dc[j ^ 1];
            atomic_store(&d->next, 0);
            mbh_parallel(fd_task, d, nw);
            fdpk_ctx pk = {obv, ps, tiles[j ^ 1], kt, (d->R * OW + 1) / 2, ncv};
            atomic_store(&pk.next, 0);
            mbh_parallel(fdpk_task, &pk, nw);
        }
        if (add && b + 1 < nb)                                     /* ad[(b + 1) & 1] is free once epilogue b - 1 is done */
            adl[j ^ 1] = cmpo ? mbh_dma_1d(ad[j ^ 1], A + (size_t)(b + 1) * R * OW * nrow, nrow * (uint32_t)(BROWS(b + 1) * OW))
                              : mbh_dma_2d(ad[j ^ 1], A + (size_t)(b + 1) * R * OW * nrow, nrow, (uint32_t)(BROWS(b + 1) * OW), ostr, nrow);
        g_fdwpstat[2] += t1 - t0; g_fdwpstat[3] += t2 - t1;
        g_f16stat[5] += t2 - t0; g_f16stat[7] += t1 - t0;          /* HTP_LSTAT: x5 = band step, x6 = hmx */
        if (b >= 1) {
            const int y0 = (b - 1) * R, Mb = BROWS(b - 1) * OW;
            odma[j ^ 1] = head ? mbh_dma_1d(Y + (size_t)y0 * OW * 2, os[j ^ 1], (uint32_t)Mb * 2)
                               : cmpo ? mbh_dma_1d(Y + (size_t)y0 * OW * nrow, os[j ^ 1], (uint32_t)Mb * nrow)
                                      : mbh_dma_2d(Y + (size_t)y0 * OW * nrow, os[j ^ 1], nrow, (uint32_t)Mb, nrow, ostr);
        }
    }
    #undef HI
    #undef ISSUE
    #undef BROWS
    #undef SKDMA
    mbh_dma_drain();
    return 0;
}

/* ---------------- MBH_FDSTEM (59): the stem conv 3x3 / s2 / p1, IC 3 -> OC <= 32, fp32 NCHW input, NHWC binary16 out ----
 * The input cast and the im2col (K = 27) are built in VTCM: per output row and 64-pixel segment, the 27 column vectors
 * (even / odd deal of each input row, kw = 0 shifted by one pixel) are transposed by a 5-round word-shuffle network into
 * HMX activation tiles (pixel x k); one HMX tile product per 32 pixels with the stem LIN16's first weight tile and bias
 * bank; unpack (vdeal) + act (relu6) gives NHWC rows. ip[0] IH, ip[1] IW (input, even), ip[2] act; in0 x f32 [3][IH][IW];
 * w / bank = the stem linear's tiles / banks; out0 y [IH/2 * IW/2][32]. */
typedef struct { const uint8_t *xin; uint8_t *tiles, *C, *out; int IH, IW, OW, nseg, act; atomic_int next; } fdst_ctx;
static void fdst_build(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdst_ctx *c = vc;
    const int OH = c->IH / 2;
    for (;;) {
        const int oy = atomic_fetch_add(&c->next, 1);
        if (oy >= OH) break;
        HVX_Vector prevO[9];
        for (int i = 0; i < 9; i++) prevO[i] = Q6_V_vzero();
        for (int sg = 0; sg < c->nseg; sg++) {
            HVX_Vector v[32];
            for (int k = 27; k < 32; k++) v[k] = Q6_V_vzero();
            for (int ic = 0; ic < 3; ic++)
                for (int kh = 0; kh < 3; kh++) {
                    const int r = 2 * oy + kh - 1, q = ic * 3 + kh, k = q * 3;
                    if (r < 0 || r >= c->IH) { v[k] = v[k + 1] = v[k + 2] = Q6_V_vzero(); continue; }
                    const uint8_t *row = c->xin + ((size_t)ic * c->IH + r) * c->IW * 4 + (size_t)sg * 512;
                    const int nv = (c->IW - sg * 128) / 32;            /* fp32 vectors of this segment (<= 4) */
                    HVX_Vector a[4];
                    for (int i = 0; i < 4; i++) a[i] = i < nv ? vld(row + 128 * i) : Q6_V_vzero();
                    const HVX_VectorPair d0 = Q6_W_vdeal_VVR(a[1], a[0], -4), d1 = Q6_W_vdeal_VVR(a[3], a[2], -4);
                    const HVX_Vector E = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(d0), Q6_V_lo_W(d1)));
                    const HVX_Vector O = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_hi_W(d0), Q6_V_hi_W(d1)));
                    v[k] = Q6_V_vlalign_VVR(O, prevO[q], 2);
                    v[k + 1] = E;
                    v[k + 2] = O;
                    prevO[q] = O;
                }
#pragma clang loop unroll(full)
            for (int rnd = 0; rnd < 5; rnd++) {
                HVX_Vector n2[32];
#pragma clang loop unroll(full)
                for (int i = 0; i < 16; i++) {
                    const HVX_VectorPair p = Q6_W_vshuff_VVR(v[i + 16], v[i], -4);
                    n2[2 * i] = Q6_V_lo_W(p);
                    n2[2 * i + 1] = Q6_V_hi_W(p);
                }
#pragma clang loop unroll(full)
                for (int i = 0; i < 32; i++) v[i] = n2[i];
            }
            uint8_t *t = c->tiles + ((size_t)oy * c->nseg * 2 + sg * 2) * T16;
            for (int j = 0; j < 16; j++) { vst(t + j * 128, v[j]); vst(t + T16 + j * 128, v[16 + j]); }
        }
    }
}
static void fdst_unpack(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdst_ctx *c = vc;
    const int OH = c->IH / 2, nt = c->nseg * 2;
    for (;;) {
        const int oy = atomic_fetch_add(&c->next, 1);
        if (oy >= OH) break;
        for (int t = 0; t < nt; t++)
            for (int i = 0; i < 16; i++) {
                const int px = t * 32 + 2 * i;
                if (px >= c->OW) break;
                HVX_Vector y = Q6_Vh_vdeal_Vh(vld(c->C + ((size_t)oy * nt + t) * T16 + i * 128));
                y = fdep_act(y, c->act);
                vst(c->out + ((size_t)oy * c->OW + px) * 64, y);
            }
    }
}
static int fdstem_op(const mbh_op *op, uint8_t *base)
{
    const int IH = op->ip[0], IW = op->ip[1], act = op->ip[2], OH = IH / 2, OW = IW / 2, nseg = (OW + 63) / 64;
    if ((IW & 31) || (IH & 1) || OW > 128) return AEE_EBADPARM;
    const uint32_t xb = (uint32_t)3 * IH * IW * 4, tb = (uint32_t)OH * nseg * 2 * T16, ob = (uint32_t)OH * OW * 64;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *xin = V + off; off = al(off + xb, 2048);
    uint8_t *tiles = V + off; off = al(off + tb, 2048);
    uint8_t *Cb = V + off; off = al(off + tb, 2048);
    uint8_t *ost = V + off; off = al(off + ob, 2048);
    uint8_t *W = V + off; off = al(off + T16, 2048);
    uint8_t *bk = V + off; off = al(off + 256, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    mbh_dma_1d(W, base + op->w, T16);
    mbh_dma_1d(bk, base + op->bank, 256);
    mbh_dma_wait(mbh_dma_1d(xin, base + op->in0, xb));
    const int nw = mbh_nworkers();
    fdst_ctx c = {xin, tiles, Cb, ost, IH, IW, OW, nseg, act};
    atomic_store(&c.next, 0);
    mbh_parallel(fdst_build, &c, nw);
    fd_hmx_bias(bk);
    for (int t = 0; t < OH * nseg * 2; t++) fd_hmx_tile(tiles + (size_t)t * T16, W, 1, Cb + (size_t)t * T16);
    __asm__ volatile("syncht\n" ::: "memory");
    atomic_store(&c.next, 0);
    mbh_parallel(fdst_unpack, &c, nw);
    mbh_dma_1d(base + op->out0, ost, ob);
    mbh_dma_drain();
    return 0;
}

int mbh_fd(const mbh_op *op, uint8_t *base)
{
    switch (op->kind) {
    case 56: return fdw_op(op, base);
    case 57: return fdh_op(op, base);
    case 58: return fdwp_op(op, base);
    case 59: return fdstem_op(op, base);
    }
    return AEE_EBADPARM;
}
