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
#include <string.h>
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
    void (*ufn)(const void *c, int r, int cv, int x0, int x1);
    uint8_t *tiles;                       /* MBH_FDWP: outputs go straight into HMX activation tiles [rt][kt] (NULL: ob) */
    int kt;
    uint32_t ips;                         /* input pixel stride in the slots (ps, or C * 2: compact rows, unaligned loads) */
    atomic_int next;
    int odd;                              /* tiles with OW odd: pixel pairs straddle rows, one masked store per pixel */
    int ovc;                              /* tail of a row as one overcomputed 4-wide step */
    int nseg, segw, xw;                   /* work unit = (row, vector, x segment of segw of the xw output (u = 2: input) pixels) */
} fdw_ctx;
#define T16 2048u
/* store four consecutive output pixels (band pixel index q, 64-channel vector cv): ob rows, or HMX activation tiles
 * (element (r, c) at half (r / 2) 64 + 2 c + r % 2: a pixel pair is one vshuff, q even) */
typedef struct { uint8_t *tiles; int kt, odd; uint32_t ps; } fd_sto;   /* store targets, copied once per unit (no reloads) */
/* one pixel q into the tiles: its 64 lanes go to the (q & 1) halves of tile row pair q / 2 of tiles 2 cv, 2 cv + 1 */
static inline __attribute__((always_inline)) void fd_st1(const fd_sto *c, int q, int cv, HVX_Vector a)
{
    uint8_t *t = c->tiles + ((size_t)(q >> 5) * c->kt + 2 * cv) * T16 + ((q & 31) >> 1) * 128;
    const HVX_VectorPair d = Q6_W_vshuff_VVR(a, a, -2);
    const HVX_VectorPred m = Q6_Q_vand_VR(Q6_V_vsplat_R(-1), (q & 1) ? 0xFFFF0000u : 0x0000FFFFu);
    Q6_vmem_QRIV(m, (HVX_Vector *)t, Q6_V_lo_W(d));
    Q6_vmem_QRIV(m, (HVX_Vector *)(t + T16), Q6_V_hi_W(d));
}
static inline __attribute__((always_inline)) void fd_st2(const fd_sto *c, uint8_t *o, int q, int cv, HVX_Vector a0, HVX_Vector a1)
{
    if (c->tiles && c->odd) {
        fd_st1(c, q, cv, a0);
        fd_st1(c, q + 1, cv, a1);
    } else if (c->tiles) {
        uint8_t *t = c->tiles + ((size_t)(q >> 5) * c->kt + 2 * cv) * T16 + ((q & 31) >> 1) * 128;
        const HVX_VectorPair d = Q6_W_vshuff_VVR(a1, a0, -2);
        vst(t, Q6_V_lo_W(d));
        vst(t + T16, Q6_V_hi_W(d));
    } else {
        vst(o, a0);
        vst(o + c->ps, a1);
    }
}
static inline __attribute__((always_inline)) void fd_st4(const fd_sto *c, uint8_t *o, int q, int cv, HVX_Vector a0, HVX_Vector a1,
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
static inline __attribute__((always_inline)) void fd_unit(const fdw_ctx *c, int r, int cv, int x0, int x1, const int K, const int S,
                                                          const int ACT, const int ACC, const int CPT)
{
    const fd_sto so = {c->tiles, c->kt, c->odd, c->ps};
    const int oy = c->y0 + r;
    const uint32_t ps = c->ps, ips = CPT ? c->ips : c->ps;
    const uint8_t *rp[5];
#pragma clang loop unroll(full)
    for (int kh = 0; kh < K; kh++) rp[kh] = fd_row(c, oy * S - c->P + kh) + (size_t)cv * 128;
    const HVX_Vector *w = (const HVX_Vector *)(c->wv + (size_t)cv * c->nwv * 128);
    const HVX_Vector b = vld(c->bv + (size_t)cv * 128);
    uint8_t *o = c->ob + ((size_t)r * c->OW) * ps + (size_t)cv * 128;
    const int OW = c->OW, XE = x1;
    int x = x0;
    for (; x + 4 <= XE; x += 4) {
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
        fd_st4(&so, o + (size_t)x * ps, r * OW + x, cv, fd_act(a0, ACT), fd_act(a1, ACT), fd_act(a2, ACT), fd_act(a3, ACT));
    }
    if (x < XE && so.tiles && c->ovc) {                 /* last 1-3 pixels as one 4-wide step (reads past the row end stay in
                                                         * VTCM; only the valid outputs are stored, the same arithmetic) */
        HVX_Vector a[4] = {b, b, b, b};
#pragma clang loop unroll(full)
        for (int kh = 0; kh < K; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * S * ips;
            HVX_Vector v[12];
#pragma clang loop unroll(full)
            for (int j = 0; j < K + 3 * S; j++) v[j] = LDV(p + (size_t)j * ips);
#pragma clang loop unroll(full)
            for (int kw = 0; kw < K; kw++) {
                const HVX_Vector wk = w[kh * K + kw];
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; i++) a[i] = FMA(a[i], v[kw + i * S], wk);
            }
        }
        for (int i = 0; x + i < XE; i++) fd_st1(&so, r * OW + x + i, cv, fd_act(a[i], ACT));
        x = XE;
    }
    if (so.tiles && !so.odd)                            /* tiles: OW even, pairs */
        for (; x + 2 <= XE; x += 2) {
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
            fd_st2(&so, o + (size_t)x * ps, r * OW + x, cv, fd_act(a0, ACT), fd_act(a1, ACT));
        }
    for (; x < XE; x++) {
        HVX_Vector a0 = b;
#pragma clang loop unroll(full)
        for (int kh = 0; kh < K; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * S * ips;
#pragma clang loop unroll(full)
            for (int kw = 0; kw < K; kw++) a0 = FMA(a0, LDV(p + (size_t)kw * ips), w[kh * K + kw]);
        }
        if (so.tiles) fd_st1(&so, r * OW + x, cv, fd_act(a0, ACT));
        else vst(o + (size_t)x * ps, fd_act(a0, ACT));
    }
}

/* u = 2: output row y = 2n + py reads input rows n - 1 .. n + 1; input pixel m gives outputs 2m (px 0) and 2m + 1 (px 1)
 * from input columns m - 1 .. m + 1 (slot pixels m .. m + 2); weight set [py][px][3][3] */
static inline __attribute__((always_inline)) void fd_unit_up(const fdw_ctx *c, int r, int cv, int m0, int m1, const int ACT, const int ACC,
                                                             const int HW)
{
    const fd_sto so = {c->tiles, c->kt, c->odd, c->ps};
    const int oy = c->y0 + r, n = oy >> 1, py = oy & 1;
    const uint32_t ps = c->ps;
    const uint8_t *rp[3];
#pragma clang loop unroll(full)
    for (int a = 0; a < 3; a++) rp[a] = fd_row(c, n - 1 + a) + (size_t)cv * 128;
    const HVX_Vector *wsrc = (const HVX_Vector *)(c->wv + ((size_t)cv * 36 + py * 18) * 128);
    HVX_Vector wl[18];                                   /* HW: the 18 weight vectors in registers (no reloads after stores) */
    if (HW)
#pragma clang loop unroll(full)
        for (int k = 0; k < 18; k++) wl[k] = wsrc[k];
    const HVX_Vector *w0 = HW ? wl : wsrc, *w1 = w0 + 9;
    const HVX_Vector b = vld(c->bv + (size_t)cv * 128);
    uint8_t *o = c->ob + ((size_t)r * c->OW) * ps + (size_t)cv * 128;
    const int IW = m1;
    int m = m0;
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
        fd_st4(&so, o + (size_t)(2 * m) * ps, r * c->OW + 2 * m, cv, fd_act(a0, ACT), fd_act(a1, ACT), fd_act(a2, ACT), fd_act(a3, ACT));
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
        fd_st2(&so, o + (size_t)(2 * m) * ps, r * c->OW + 2 * m, cv, fd_act(a0, ACT), fd_act(a1, ACT));
    }
}

#define FD_UNIT(NAME, K, S, ACT, ACC)                                                               \
    static void NAME(const void *vc, int r, int cv, int x0, int x1)                                 \
    {                                                                                               \
        if (K == 0) fd_unit_up(vc, r, cv, x0, x1, ACT, ACC, 0);                                     \
        else fd_unit(vc, r, cv, x0, x1, K, S, ACT, ACC, 0);                                         \
    }
#define FD_SET(A)                                                                                   \
    FD_UNIT(fd_t31##A, 3, 1, A, 1) FD_UNIT(fd_t32##A, 3, 2, A, 1) FD_UNIT(fd_t51##A, 5, 1, A, 1)   \
    FD_UNIT(fd_t52##A, 5, 2, A, 1) FD_UNIT(fd_tu##A, 0, 1, A, 1)                                    \
    FD_UNIT(fd_s31##A, 3, 1, A, 0) FD_UNIT(fd_s32##A, 3, 2, A, 0) FD_UNIT(fd_s51##A, 5, 1, A, 0)   \
    FD_UNIT(fd_s52##A, 5, 2, A, 0) FD_UNIT(fd_su##A, 0, 1, A, 0)
FD_SET(0) FD_SET(1) FD_SET(2)
typedef void (*fdu_fn)(const void *c, int r, int cv, int x0, int x1);
#define FD_UNITC(NAME, S, ACT) static void NAME(const void *vc, int r, int cv, int x0, int x1) { fd_unit(vc, r, cv, x0, x1, 3, S, ACT, 0, 1); }
FD_UNITC(fd_c10, 1, 0) FD_UNITC(fd_c11, 1, 1) FD_UNITC(fd_c12, 1, 2) FD_UNITC(fd_c20, 2, 0) FD_UNITC(fd_c21, 2, 1) FD_UNITC(fd_c22, 2, 2)
#define FD_UNITH(NAME, ACT) static void NAME(const void *vc, int r, int cv, int x0, int x1) { fd_unit_up(vc, r, cv, x0, x1, ACT, 0, 1); }
FD_UNITH(fd_h0, 0) FD_UNITH(fd_h1, 1) FD_UNITH(fd_h2, 2)
static fdu_fn const g_fd_units_h[3] = {fd_h0, fd_h1, fd_h2};     /* u = 2, separate products / sums, weights in registers */
static fdu_fn const g_fd_units_c[2][3] = {{fd_c10, fd_c11, fd_c12}, {fd_c20, fd_c21, fd_c22}};   /* K 3, compact input rows */
/* [acc 0 / 1][kernel: 3s1 3s2 5s1 5s2 up][act] */
static fdu_fn const g_fd_units[2][5][3] = {
    {{fd_s310, fd_s311, fd_s312}, {fd_s320, fd_s321, fd_s322}, {fd_s510, fd_s511, fd_s512}, {fd_s520, fd_s521, fd_s522}, {fd_su0, fd_su1, fd_su2}},
    {{fd_t310, fd_t311, fd_t312}, {fd_t320, fd_t321, fd_t322}, {fd_t510, fd_t511, fd_t512}, {fd_t520, fd_t521, fd_t522}, {fd_tu0, fd_tu1, fd_tu2}}};
/* C = 32 (Cp 64), K 3, S 1, compact input rows, tiles even OW: two pixels per vector (lanes 0-31 pixel x, 32-63 pixel
 * x + 1, weights / bias duplicated in both halves); the per-element products and sums are those of fd_unit; a vector
 * [y_x | y_x+1] is one tile row pair of k-tile 0 after a halfword shuffle (k-tile 1, channels 32-63, stays zero) */
static inline __attribute__((always_inline)) HVX_Vector fd_dup64(HVX_Vector v) { return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), v, Q6_V_vror_VR(v, 64)); }
static inline __attribute__((always_inline)) void fd_unit_p2(const fdw_ctx *c, int r, int x0, int x1, const int ACT)
{
    const int oy = c->y0 + r, OW = c->OW;
    const uint32_t ips = c->ips;
    const uint8_t *rp[3];
#pragma clang loop unroll(full)
    for (int kh = 0; kh < 3; kh++) rp[kh] = fd_row(c, oy - c->P + kh);
    const HVX_Vector *wsrc = (const HVX_Vector *)c->wv;
    HVX_Vector w[9];
#pragma clang loop unroll(full)
    for (int k = 0; k < 9; k++) w[k] = fd_dup64(wsrc[k]);
    const HVX_Vector b = fd_dup64(vld(c->bv));
    int x = x0;
    for (; x + 8 <= x1; x += 8) {
        HVX_Vector a0 = b, a1 = b, a2 = b, a3 = b;
#pragma clang loop unroll(full)
        for (int kh = 0; kh < 3; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * ips;
            HVX_Vector v[9];
#pragma clang loop unroll(full)
            for (int j = 0; j < 9; j++) v[j] = *(const HVX_UVector *)(p + (size_t)j * ips);
#pragma clang loop unroll(full)
            for (int kw = 0; kw < 3; kw++) {
                const HVX_Vector wk = w[kh * 3 + kw];
                a0 = hadd(a0, hmul(v[kw], wk));
                a1 = hadd(a1, hmul(v[kw + 2], wk));
                a2 = hadd(a2, hmul(v[kw + 4], wk));
                a3 = hadd(a3, hmul(v[kw + 6], wk));
            }
        }
        const int q = r * OW + x;
        uint8_t *t = c->tiles + (size_t)(q >> 5) * c->kt * T16 + ((q & 31) >> 1) * 128;
        vst(t, Q6_Vh_vshuff_Vh(fd_act(a0, ACT)));
        vst(t + 128, Q6_Vh_vshuff_Vh(fd_act(a1, ACT)));
        t = c->tiles + (size_t)((q + 4) >> 5) * c->kt * T16 + (((q + 4) & 31) >> 1) * 128;
        vst(t, Q6_Vh_vshuff_Vh(fd_act(a2, ACT)));
        vst(t + 128, Q6_Vh_vshuff_Vh(fd_act(a3, ACT)));
    }
    for (; x + 2 <= x1; x += 2) {
        HVX_Vector a0 = b;
#pragma clang loop unroll(full)
        for (int kh = 0; kh < 3; kh++) {
            const uint8_t *p = rp[kh] + (size_t)x * ips;
#pragma clang loop unroll(full)
            for (int kw = 0; kw < 3; kw++) a0 = hadd(a0, hmul(*(const HVX_UVector *)(p + (size_t)kw * ips), w[kh * 3 + kw]));
        }
        const int q = r * OW + x;
        vst(c->tiles + (size_t)(q >> 5) * c->kt * T16 + ((q & 31) >> 1) * 128, Q6_Vh_vshuff_Vh(fd_act(a0, ACT)));
    }
}
static void fd_p2_0(const void *vc, int r, int cv, int x0, int x1) { (void)cv; fd_unit_p2(vc, r, x0, x1, 0); }
static void fd_p2_1(const void *vc, int r, int cv, int x0, int x1) { (void)cv; fd_unit_p2(vc, r, x0, x1, 1); }
static void fd_p2_2(const void *vc, int r, int cv, int x0, int x1) { (void)cv; fd_unit_p2(vc, r, x0, x1, 2); }
static fdu_fn const g_fd_units_p2[3] = {fd_p2_0, fd_p2_1, fd_p2_2};
/* work unit u of a band: (row, vector, x segment); nunits = R ncv nseg */
static inline void fd_do_unit(const fdw_ctx *c, int u)
{
    const int sg = u % c->nseg, rc = u / c->nseg, r = rc / c->ncv, cv = rc - r * c->ncv;
    const int x0 = sg * c->segw, x1 = sg == c->nseg - 1 ? c->xw : x0 + c->segw;
    c->ufn(c, r, cv, x0, x1);
}
static void fd_task(void *vc, int wk, int nw)
{
    (void)wk; (void)nw;
    fdw_ctx *c = vc;
    for (;;) {
        const int u0 = atomic_fetch_add(&c->next, 1);
        if (u0 >= c->nunits) break;
        fd_do_unit(c, u0);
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
        c.nseg = 1; c.xw = c.segw = up ? OW / 2 : OW;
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
static int g_fdu_ep = 4, g_fdu_pk = 8;  /* row pairs per epilogue / expand-epilogue unit and per pack unit (n2 knob) */
typedef struct { const uint8_t *C; uint8_t *out; const uint8_t *add; int nt, npair, act; uint32_t ostr; HVX_Vector hw, hb; atomic_int next; const uint8_t *Cs;
                 int cmp, f32;
                 int tout, tad, ntc, gp0, ntk; } fdep_ctx;  /* tout / tad: output / addend in the HMX tile layout, global pair gp0 =
                                                          * band pixel 0 / 2, buffers start at tile row gp0 / 16 */  /* f32: head output as binary32 (the fused output cast) */      /* cmp: out / addend rows compact (ostr = N * 2 < nt * 64): masked unaligned stores */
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
    /* ADD 1: + addend rows; ADD 2: + the skip GEMM's tiles Cs (same tile layout as C); fields in locals (no reloads
     * after the vector stores) */
    const int nt = e->nt, ncp = nt / 2, np = e->npair;
    const uint32_t ostr = e->ostr;
    const uint8_t *const C = e->C, *const Cs = e->Cs, *const AD = e->add;
    uint8_t *const OUT = e->out;
    const int ke = k + g_fdu_ep < np ? k + g_fdu_ep : np;
    for (int rp = k; rp < ke; rp++) {
        const size_t to = (size_t)(rp >> 4) * nt * T16 + (rp & 15) * 128;
        const uint8_t *c = C + to, *cs = ADD == 2 ? Cs + to : NULL;
        uint8_t *o0 = OUT + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
        const uint8_t *a0 = ADD == 1 ? AD + (size_t)(2 * rp) * ostr : NULL, *a1 = ADD == 1 ? a0 + ostr : NULL;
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
/* tile-layout output (HMX-native activation layout, no deal): row pair q of the band = global pair gp0 + q; the C tile
 * vector is the output tile vector (act, + the addend tile vector), padded column tiles zero (they are a later A's K pad) */
static inline __attribute__((always_inline)) void fdep_tiles(fdep_ctx *e, int k, const int ACT, const int ADD)
{
    const int nt = e->nt, ntk = e->ntk, ntc = e->ntc < ntk ? e->ntc : ntk, np = e->npair, gp0 = e->gp0, r0 = gp0 >> 4;
    const uint8_t *const C = e->C, *const AD = e->add;
    uint8_t *const OUT = e->out;
    const int ke = k + g_fdu_ep < np ? k + g_fdu_ep : np;
    const HVX_Vector z = Q6_V_vzero();
    for (int q = k; q < ke; q++) {
        const int gp = gp0 + q;
        const size_t go = ((size_t)((gp >> 4) - r0) * ntk) * T16 + (gp & 15) * 128;
        const uint8_t *c = C + (size_t)(q >> 4) * nt * T16 + (q & 15) * 128;
        for (int ct = 0; ct < ntc; ct++) {
            HVX_Vector y = fdep_act(vld(c + (size_t)ct * T16), ACT);
            if (ADD) y = hadd(y, vld(AD + go + (size_t)ct * T16));
            vst(OUT + go + (size_t)ct * T16, y);
        }
        for (int ct = ntc; ct < ntk; ct++) vst(OUT + go + (size_t)ct * T16, z);
    }
}
static void fdeph_grp(fdep_ctx *e, int gi);
/* epilogue unit: 4 row pairs, or (head) a group of 32 row pairs */
static void fdep_one(fdep_ctx *e, int unit, int head)
{
    if (head) { fdeph_grp(e, unit); return; }
    const int ad = e->Cs ? 2 : e->add != NULL, k = unit * g_fdu_ep;
    if (e->tout) {
        switch (e->act * 2 + (e->add != NULL)) {
        case 12: fdep_tiles(e, k, 6, 0); break;
        case 13: fdep_tiles(e, k, 6, 1); break;
        case 112: fdep_tiles(e, k, 56, 0); break;
        case 113: fdep_tiles(e, k, 56, 1); break;
        case 1: fdep_tiles(e, k, 0, 1); break;
        default: fdep_tiles(e, k, 0, 0); break;
        }
        return;
    }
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
        /* channels 0-31 of the row pair are one tile vector: its halfword deal is [row 2i | row 2i + 1], the same lanes
         * as the old two-tile deal + mux (the padding column tile is not read) */
        (void)lo64;
        t[i] = hmul(fdep_act(Q6_Vh_vdeal_Vh(vld(c)), 6), e->hw);
    }
#pragma clang loop unroll(full)
    for (int n = 16; n >= 1; n >>= 1)
#pragma clang loop unroll(full)
        for (int i = 0; i < n; i++) {
            const HVX_VectorPair d = Q6_W_vdeal_VVR(t[2 * i + 1], t[2 * i], -2);
            t[i] = hadd(Q6_V_lo_W(d), Q6_V_hi_W(d));
        }
    const HVX_Vector y = hadd(t[0], e->hb);
    if (e->f32) {                                          /* exact widening, pixel order kept (ld64's shuffle) */
        const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(y);
        const HVX_VectorPair o = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
        vst(e->out + (size_t)gi * 256, Q6_V_lo_W(o));
        vst(e->out + (size_t)gi * 256 + 128, Q6_V_hi_W(o));
    } else
        vst(e->out + (size_t)gi * 128, y);
}

extern uint64_t g_f16stat[8];
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);
uint64_t g_fdwpstat[6];                  /* 0 dw-only prologue, 1 pack, 2 hmx (executor), 3 join wait, 4 waits */
/* per MBH_FDWP call of one run (HTP_LSTAT, probe 25), qtimer ticks: 0 total, 1 setup (DMA issue, zeroing), 2 expand
 * pre-phase, 3 expand hmx, 4 prologue (dw band 0), 5 band steps, 6 band hmx, 7 join wait after hmx; 8..11 worker thread
 * sums (HTP_FD_DBG bit 128): dw, epilogue, skip pack, expand epilogue; 12 bands, 13 kernel id (C | OH << 16) */
#define FDX_N 32
uint64_t g_fdx[FDX_N][14];
int g_fdxn, g_fdwst;
#define FDWT(k, X) do { if (g_fdwst) { const uint64_t _t = mbh_qt(); X; if (g_fdxn < FDX_N) __atomic_fetch_add(&g_fdx[g_fdxn][k], mbh_qt() - _t, __ATOMIC_RELAXED); } else { X; } } while (0)
int mbh_fd_stat(uint8_t *dst, int m)
{
    const int need = 8 + (int)sizeof g_fdx;
    if (m < need) return -1;
    memcpy(dst, &g_fdxn, 4);
    memcpy(dst + 8, g_fdx, sizeof g_fdx);
    memset(g_fdx, 0, sizeof g_fdx);
    g_fdxn = 0;
    return 0;
}
/* one worker job of the pipeline: depthwise units of band b + 1 (into tiles), then epilogue units of band b - 1 */
/* expand epilogue into the depthwise input slots: C tiles (pixel x Cp) of a chunk of expand rows -> act -> slot pixels */
typedef struct { const uint8_t *C; uint8_t *slots; uint32_t sbytes, ps; int P, IW, nt, act, p0, npair, pend; } fdes_ctx;   /* pend: pixels in the tensor */
static inline __attribute__((always_inline)) void fdes_rows(const fdes_ctx *e, int k, const int ACT)
{
    const int nt = e->nt, ncp = nt / 2, ke = k + g_fdu_ep < e->npair ? k + g_fdu_ep : e->npair, IW = e->IW, PP = e->P, p0 = e->p0, pend = e->pend;
    const uint32_t sb = e->sbytes, ps = e->ps;
    const uint8_t *const C = e->C;
    uint8_t *const SL = e->slots;
    int p = p0 + 2 * k, row = p / IW, col = p - row * IW;
    for (int rp = k; rp < ke; rp++) {
        const uint8_t *c = C + (size_t)(rp >> 4) * nt * T16 + (rp & 15) * 128;
        uint8_t *o0 = SL + (size_t)row * sb + (size_t)(PP + col) * ps;
        if (++col == IW) { col = 0; row++; }
        uint8_t *o1 = SL + (size_t)row * sb + (size_t)(PP + col) * ps;
        const int last = p0 + 2 * rp + 1 >= pend;                 /* odd pixel count: no second pixel */
        if (++col == IW) { col = 0; row++; }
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
    case 56: fdes_rows(e, unit * g_fdu_ep, 56); break;
    case 6: fdes_rows(e, unit * g_fdu_ep, 6); break;
    default: fdes_rows(e, unit * g_fdu_ep, 0); break;
    }
}
/* skip / expand input pack unit: 8 row pairs of compact rows (sstr bytes = K * 2, any alignment) into tiles */
static inline void fdpk_unit(const fdpk_ctx *p, int unit)
{
    const int k = unit * g_fdu_pk, ke = k + g_fdu_pk < p->npair ? k + g_fdu_pk : p->npair, kt = p->kt, nsg = p->nseg;
    const uint32_t rb = p->sstr;
    const uint8_t *const SRC = p->src;
    uint8_t *const TL = p->tiles;
    for (int pr = k; pr < ke; pr++) {
        const uint8_t *r0 = SRC + (size_t)(2 * pr) * rb, *r1 = r0 + rb;
        uint8_t *d = TL + (size_t)(pr >> 4) * kt * T16 + (pr & 15) * 128;
        for (int sg = 0; sg < nsg; sg++) {
            const int nb = (int)rb - 128 * sg;                 /* valid bytes of this 64-column segment */
            const HVX_VectorPred q = Q6_Q_vsetq2_R(nb < 128 ? nb : 128);
            const HVX_Vector a0 = Q6_V_vmux_QVV(q, *(const HVX_UVector *)(r0 + 128 * sg), Q6_V_vzero());
            const HVX_Vector a1 = Q6_V_vmux_QVV(q, *(const HVX_UVector *)(r1 + 128 * sg), Q6_V_vzero());
            HVX_VectorPair qq = Q6_W_vshuff_VVR(a1, a0, -2);
            vst(d + (size_t)(2 * sg) * T16, Q6_V_lo_W(qq));
            vst(d + (size_t)(2 * sg + 1) * T16, Q6_V_hi_W(qq));
        }
    }
}
/* one worker job of a pipeline step; unit order: depthwise, expand epilogue, expand pack, skip pack, epilogue */
/* opt-in HMX depthwise (u = 2): the last hk output rows of a band run on HMX as 9-tap accumulations with diagonal
 * weight tiles (fp32 accumulation, one rounding: not the HVX arithmetic, so opt-in). Pack: input rows n - 1 .. n + 1 of
 * each output row pair (centre n) into tiles at the three window offsets b (slot pixel 32 mb + b + i); post: the px 0 /
 * px 1 results of a pair of input pixels become the output pixel pairs (2m, 2m + 1) of the pointwise A tiles. */
typedef struct {
    const fdw_ctx *dw;                     /* slots / rows of the band (y0) */
    uint8_t *pk;                           /* [hk / 2][3 a][3 b][nmb][nct] tiles */
    const uint8_t *hc;                     /* [hk][2 px][nmb][nct] tiles */
    uint8_t *tiles;                        /* pointwise A tiles of the band */
    int r0, hk, nmb, nct, ncv, kt, OW, IW, act, y0;
} fdhd_ctx;
static void fdhd_pack(const fdhd_ctx *h, int u)
{
    const int cv = u % h->ncv, t1 = u / h->ncv, mb = t1 % h->nmb, t2 = t1 / h->nmb, b = t2 % 3, t3 = t2 / 3, a = t3 % 3, j = t3 / 3;
    const fdw_ctx *c = h->dw;
    const int n = (h->y0 + h->r0 + 2 * j) >> 1;
    const uint8_t *row = fd_row(c, n - 1 + a) + (size_t)cv * 128 + (size_t)(32 * mb + b) * c->ps;
    uint8_t *d = h->pk + ((size_t)((((j * 3 + a) * 3 + b) * h->nmb + mb) * h->nct + 2 * cv)) * T16;
    const uint32_t ps = c->ps;
    for (int i = 0; i < 16; i++) {
        const HVX_VectorPair q = Q6_W_vshuff_VVR(vld(row + (size_t)(2 * i + 1) * ps), vld(row + (size_t)(2 * i) * ps), -2);
        vst(d + i * 128, Q6_V_lo_W(q));
        vst(d + T16 + i * 128, Q6_V_hi_W(q));
    }
}
static void fdhd_post(const fdhd_ctx *h, int u)
{
    const int cv = u % h->ncv, t1 = u / h->ncv, mb = t1 % h->nmb, rr = t1 / h->nmb, r = h->r0 + rr;
    for (int hh = 0; hh < 2; hh++) {
        const int ct = 2 * cv + hh;
        const uint8_t *c0 = h->hc + ((size_t)(((rr * 2 + 0) * h->nmb + mb) * h->nct + ct)) * T16;
        const uint8_t *c1 = h->hc + ((size_t)(((rr * 2 + 1) * h->nmb + mb) * h->nct + ct)) * T16;
        for (int i = 0; i < 16; i++) {
            const int m = 32 * mb + 2 * i;
            if (m >= h->IW) break;
            const HVX_VectorPair q = Q6_W_vshuff_VVR(Q6_Vh_vdeal_Vh(vld(c1 + i * 128)), Q6_Vh_vdeal_Vh(vld(c0 + i * 128)), -2);
            HVX_Vector lo = Q6_V_lo_W(q), hi = Q6_V_hi_W(q);
            if (h->act >= 1) { lo = fd_act(lo, 1); hi = fd_act(hi, 1); }
            if (h->act == 2) { lo = Q6_Vhf_vmin_VhfVhf(lo, Q6_Vh_vsplat_R(0x4600)); hi = Q6_Vhf_vmin_VhfVhf(hi, Q6_Vh_vsplat_R(0x4600)); }
            const int q0 = r * h->OW + 2 * m;
            vst(h->tiles + ((size_t)(q0 >> 5) * h->kt + ct) * T16 + ((q0 & 31) >> 1) * 128, lo);
            if (m + 1 < h->IW) {
                const int q1 = q0 + 2;
                vst(h->tiles + ((size_t)(q1 >> 5) * h->kt + ct) * T16 + ((q1 & 31) >> 1) * 128, hi);
            }
        }
    }
}
static inline void fd_hmx_dw9(const uint8_t *const *A, const uint8_t *const *W, uint8_t *O)
{
    __asm__ volatile("mxclracc.hf\n" ::: "memory");
    for (int t = 0; t < 9; t++)
        __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(2047u), "r"(A[t]), "r"(W[t]) : "memory");
    __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
}
typedef struct { fdw_ctx *dw; fdep_ctx *ep; int nd, ne, head; atomic_int next; fdpk_ctx *pk; int np; fdes_ctx *es; int nes; fdpk_ctx *pk2; int np2;
                 fdhd_ctx *hp, *ho; int nhp, nho; } fdcombo;
static void fdcombo_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdcombo *x = vc;
    const int a0 = x->nhp, a1 = a0 + x->nho, a = a1 + x->nd, b = a + x->nes, c = b + x->np2, d = c + x->np, e = d + x->ne;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u < a0) fdhd_pack(x->hp, u);
        else if (u < a1) fdhd_post(x->ho, u - a0);
        else if (u < a) FDWT(8, fd_do_unit(x->dw, u - a1));
        else if (u < b) FDWT(11, fdes_one(x->es, u - a));
        else if (u < c) FDWT(10, fdpk_unit(x->pk2, u - b));
        else if (u < d) FDWT(10, fdpk_unit(x->pk, u - c));
        else if (u < e) FDWT(9, fdep_one(x->ep, u - d, x->head));
        else break;
    }
}
static void fdcombo_run(fdcombo *cb, int nw) { atomic_store(&cb->next, 0); mbh_parallel(fdcombo_task, cb, nw); }

/* band layout: band 0 has R0 rows, the others R (last one shorter); by[nb] = OH */
#define FD_MAXB 256
static int fd_bands(int OH, int R, int R0, int *by)
{
    int nb = 0, y = 0;
    while (y < OH && nb < FD_MAXB) { by[nb] = y; y += nb == 0 ? R0 : R; nb++; }
    by[nb] = OH;
    return y < OH ? -1 : nb;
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
    const uint64_t tq0 = mbh_qt();
    uint64_t *fx = g_fdxn < FDX_N ? g_fdx[g_fdxn] : g_fdx[FDX_N - 1];
    g_fdwst = (op->ip[10] & 128) != 0;
    fx[13] = (uint64_t)C | (uint64_t)OH << 16;
    /* fused skip projection (ip[17]): y = act(pw) + skip_in x Ws (a second HMX GEMM, K = ip[18], kt ip[19], tiles ip[20],
     * banks ip[21], skip input in1 [OH*OW][Ks]) */
    const int skip = op->ip[17], Ks = op->ip[18], kts = op->ip[19];
    if (skip && (add || head || (kts & 1) || kts * 32 < Ks)) return AEE_EBADPARM;
    const uint32_t ksb = (uint32_t)kts * 64, wsb = skip ? (uint32_t)nt * kts * T16 : 0;
    /* fused expand (ip[23] = act + 1): the depthwise input = act(x_e W_e + b_e), computed band by band as the first two
     * stages of the pipeline (pack + HMX, epilogue into the slots); x_e = out1 [IH*IW][Ke], W_e tiles = out2, banks = cs,
     * ip[22] = Ke | kte << 16 (nte * 32 = Cp) */
    const int ex = op->ip[23] != 0, acte = op->ip[23] - 1, Ke = op->ip[22] & 0xffff, kte = op->ip[22] >> 16;
    /* HMX tile layout (n2 bits 17-20): output, expand input, skip input, addend (host pass htp_fd_tiles) */
    const int tout = (op->n2 >> 17) & 1, tin = (op->n2 >> 18) & 1 && ex, tsk = (op->n2 >> 19) & 1 && skip, tad = (op->n2 >> 20) & 1 && add;
    if ((tout && head) || (tad && !tout) || ((tin || tsk) && !((op->n2 >> 16) & 1))) return AEE_EBADPARM;
    /* tile tensors carry ceil(N / 32) column tiles per 32-pixel row (no even padding); their readers use K stride
     * ceil(K / 32) and read only those tiles (K trim) */
    const int ntk = (N + 31) / 32, kae = tin ? (Ke + 31) / 32 : kte, kas = tsk ? (Ks + 31) / 32 : kts;
    /* opt-in HMX depthwise (n2 bits 24-27 = output row pairs per band on HMX; u = 2 only; out2 / cs = diag tiles / banks) */
    const int nmb = (IW + 31) / 32, nct = Cp / 32;
    int hk2 = up && !(OW & 1) && op->out2 && op->cs ? (op->n2 >> 24) & 15 : 0;
    const uint32_t hdb = (uint32_t)nct * 36 * T16 + (uint32_t)nct * 256, hpb = (uint32_t)hk2 * 9 * nmb * nct * T16, hcb = (uint32_t)hk2 * 4 * nmb * nct * T16;
    if (hk2 && hdb + 2 * hpb + 2 * hcb > (3u << 20)) hk2 = 0;          /* too large for VTCM next to the band buffers */
    /* band rows: tsk needs band pixel offsets % 32 == 0; tout / tad need them even */
    const int lowb = OW & -OW, ga = 32 / (lowb > 32 ? 32 : lowb), ralign = tsk ? ga : (tout || tad) && (OW & 1) ? 2 : 1;
    if (ex && (up || (kte & 1) || kte * 32 < Ke)) return AEE_EBADPARM;
    const int nte = Cp / 32, Me = IH * IW;
    const int cpt = C != Cp && K == 3 && !up && !ex && !(op->ip[10] & 64);  /* compact input rows (1D DMA, unaligned loads) */
    const uint32_t ps = (uint32_t)Cp * 2, ips = cpt ? (uint32_t)C * 2 : ps;
    const uint32_t sbytes = cpt ? al((uint32_t)(IW + 2 * P) * ips + 256, 128) : (uint32_t)(IW + 2 * P) * ps;
    const uint32_t wbytes = (uint32_t)ncv * (nwv + 1) * 128, pwb = (uint32_t)nt * kt * T16, nrow = (uint32_t)N * 2, ostr = (uint32_t)nt * 64;
    /* per output pixel of a band: tiles x2 (Cp) + C x2 (nt*32) + out x2 + addend x2 (+ skip staging / tiles / C) */
    const int h32 = head == 2, hb_ = h32 ? 4 : 2;              /* head output bytes per pixel */
    const uint32_t perpx = 2 * ps + 2 * (uint32_t)nt * 64 + (head ? 2 * hb_ : 2 * ostr) + (add ? 2 * ostr : 0) +
                           (skip ? (tsk ? 2 * ksb : 4 * ksb) + 2 * (uint32_t)nt * 64 : 0);
    const uint32_t fixed = al(wbytes, 2048) + al(sbytes, 2048) + al(pwb, 2048) + 2 * al((uint32_t)nt * 256, 2048) + 256 + al(wsb, 2048) +
                           16 * 4096 + (hk2 ? al(hdb, 2048) + 2 * hpb + 2 * hcb : 0) + (tout ? 4 * (uint32_t)nt * T16 : 0) + (tad ? 4 * (uint32_t)nt * T16 : 0) +
                           (ex ? al(tin ? (uint32_t)((Me + 31) & ~31) * kae * 64 : (uint32_t)Me * Ke * 2 + 512, 2048) + al((uint32_t)nte * kte * T16, 2048) + al((uint32_t)nte * 256, 2048) : 0);
    if (fixed > g_vtcm_size) return AEE_ENOMEMORY;
    /* knobs (n0): bits 0-7 = minimum number of bands (0: VTCM-sized bands only), bits 8-15 = rows of band 0 (0 = R);
     * n1 = depthwise x segment (output pixels; 0 = whole rows) */
    const int fbmin = op->n0 & 255, r0q = (op->n0 >> 8) & 255, segq = op->n1;
    g_fdu_ep = (op->n2 & 255) ? (op->n2 & 255) : 4;           /* n2: bits 0-7 epilogue unit (row pairs), 8-15 pack unit */
    g_fdu_pk = ((op->n2 >> 8) & 255) ? ((op->n2 >> 8) & 255) : 8;
    int R = (int)((768u << 10) / (perpx * (uint32_t)OW));
    if (fbmin > 0) { const int Rt = (OH + fbmin - 1) / fbmin; if (Rt < R) R = Rt; }
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    if (up) R = (R + 1) & ~1;
    if (ralign > 1) { R = R / ralign * ralign; if (R < ralign) R = ralign; if (R > OH) R = OH; }
    static int by[FD_MAXB + 1];
    int NS = 0, nb = 0, R0 = R, npmax = 0;
    uint32_t need = 0, exb = 0;
    #define HIy(y) ({ const int _y = (y); int _h = up ? (_y >> 1) + 1 : _y * SE - P + KE - 1; _h >= IH ? IH - 1 : _h; })
    #define HI(b) HIy(by[(b) + 1] - 1)
    for (;;) {
        R0 = r0q && r0q < R && ralign == 1 ? r0q : R;
        if (up) R0 = (R0 + 1) & ~1;
        nb = fd_bands(OH, R, R0, by);
        NS = up ? (hk2 ? 2 * R + 6 : R + 5) : (2 * R - 1) * S + K + 2;
        if (NS > IH || ex) NS = IH;
        npmax = 0;
        if (ex)
            for (int b = 0, h0 = -1; b < nb; b++) { const int h = HI(b), np = (h - h0) * IW + (tin ? 64 : 0); if (np > npmax) npmax = np; h0 = h; }
        const uint32_t npp = (uint32_t)((npmax + 31) & ~31);
        exb = ex ? (tin ? 0 : 2 * al(npp * (uint32_t)kte * 64 + 128 * (uint32_t)kte, 2048)) + 2 * al(npp * (uint32_t)nte * 64, 2048) : 0;
        const uint32_t mb = (uint32_t)((R * OW + 63) & ~63);
        need = fixed + (uint32_t)NS * sbytes + mb * perpx + exb + 12 * 2048;
        if ((nb > 0 && need <= g_vtcm_size) || R <= 2) break;
        R = up ? ((R / 2 + 1) & ~1) : (R + 1) / 2;
        if (ralign > 1) { R = R / ralign * ralign; if (R < ralign) R = ralign; }
    }
    if (nb <= 0 || need > g_vtcm_size) return AEE_ENOMEMORY;
    const uint32_t MBp = (uint32_t)((R * OW + 63) & ~63), npp = (uint32_t)((npmax + 31) & ~31);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *wv = V + off; off = al(off + wbytes, 2048);
    uint8_t *zrow = V + off; off = al(off + sbytes, 2048);
    uint8_t *slots = V + off; off = al(off + (uint32_t)NS * sbytes, 2048);
    uint8_t *Wr = V + off; off = al(off + pwb, 2048);
    uint8_t *banks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
    uint8_t *hwv = V + off; off = al(off + 256, 2048);
    uint8_t *tiles[2], *Cb[2], *os[2], *ad[2] = {NULL, NULL};
    const uint32_t osz = head ? MBp * hb_ : MBp * ostr;
    for (int j = 0; j < 2; j++) {
        tiles[j] = V + off; off = al(off + MBp * ps, 2048);
        Cb[j] = V + off; off = al(off + MBp * (uint32_t)nt * 64, 2048);
        os[j] = V + off; off = al(off + osz + (tout ? 2 * (uint32_t)nt * T16 : 0), 2048);
        if (add) { ad[j] = V + off; off = al(off + MBp * ostr + (tad ? 2 * (uint32_t)nt * T16 : 0), 2048); }
    }
    #define BY(b) by[b]
    #define BROWS(b) (by[(b) + 1] - by[b])
    uint8_t *sst[2] = {NULL, NULL}, *stl[2] = {NULL, NULL}, *Csb[2] = {NULL, NULL}, *Wsv = NULL, *bks = NULL;
    if (skip) {
        for (int j = 0; j < 2; j++) {
            if (!tsk) { sst[j] = V + off; off = al(off + (MBp + 2) * ksb, 2048); }
            stl[j] = V + off; off = al(off + MBp * ksb, 2048);
            Csb[j] = V + off; off = al(off + MBp * (uint32_t)nt * 64, 2048);
        }
        Wsv = V + off; off = al(off + wsb, 2048);
        bks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
    }
    uint8_t *xe = NULL, *We = NULL, *bke = NULL, *te[2] = {NULL, NULL}, *ce[2] = {NULL, NULL};
    if (ex) {
        xe = V + off; off = al(off + (tin ? (uint32_t)((Me + 31) & ~31) * kae * 64 : (uint32_t)Me * Ke * 2 + 512), 2048);
        We = V + off; off = al(off + (uint32_t)nte * kte * T16, 2048);
        bke = V + off; off = al(off + (uint32_t)nte * 256, 2048);
        for (int j = 0; j < 2; j++) {
            if (!tin) { te[j] = V + off; off = al(off + npp * (uint32_t)kte * 64 + 128 * (uint32_t)kte, 2048); }
            ce[j] = V + off; off = al(off + npp * (uint32_t)nte * 64, 2048);
        }
    }
    uint8_t *hdv = NULL, *hpk[2] = {NULL, NULL}, *hcv[2] = {NULL, NULL};
    if (hk2) {
        hdv = V + off; off = al(off + hdb, 2048);
        for (int j = 0; j < 2; j++) { hpk[j] = V + off; off += hpb; hcv[j] = V + off; off += hcb; }
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    /* DMA in order of need (a wait covers every earlier descriptor): expand input chunk 0, expand weights, depthwise
     * weights, the rest of the expand input / band-0 input rows, skip staging, pointwise (+ skip, head) weights, addend */
    int xel0 = -1, xel1 = -1, wdl = -1, wpl = -1;
    /* expand chunk e = pixels [pe[e], pe[e + 1]): through the last input row of band e (tile-layout input: rounded up to
     * whole 32-pixel tile rows, so the A tiles are the input's own tiles) */
    static int pe[FD_MAXB + 1];
    pe[0] = 0;
    for (int e = 0; e < nb; e++) {
        int q = (HI(e) + 1) * IW;
        if (tin) q = (q + 31) & ~31;
        if (q > Me || e == nb - 1) q = Me;
        pe[e + 1] = q < pe[e] ? pe[e] : q;
    }
    const uint32_t xrb = tin ? (uint32_t)kae * 64 : (uint32_t)Ke * 2;   /* xe bytes per pixel */
    const uint32_t n0b = ex ? (tin ? (uint32_t)((pe[1] + 31) & ~31) : (uint32_t)pe[1]) * xrb : 0,
                   nall = tin ? (uint32_t)((Me + 31) & ~31) * xrb : (uint32_t)Me * Ke * 2;
    if (ex) {
        xel0 = mbh_dma_1d(xe, base + op->out1, n0b);
        mbh_dma_1d(We, base + op->out2, (uint32_t)nte * kte * T16);
        xel0 = mbh_dma_1d(bke, base + op->cs, (uint32_t)nte * 256);
    }
    mbh_dma_1d(wv, base + op->ip[12], (uint32_t)ncv * nwv * 128);
    wdl = mbh_dma_1d(wv + (size_t)ncv * nwv * 128, base + op->ip[13], (uint32_t)ncv * 128);
    if (ex) xel1 = nall > n0b ? mbh_dma_1d(xe + n0b, base + op->out1 + n0b, nall - n0b) : wdl;
    const uint8_t *SK = skip ? base + op->in1 : NULL;
    #define SKDMA(b) (tsk ? mbh_dma_1d(stl[(b) & 1], SK + (size_t)(BY(b) * OW / 32) * kas * T16, (uint32_t)((BROWS(b) * OW + 31) / 32) * kas * T16) \
                          : mbh_dma_1d(sst[(b) & 1], SK + (size_t)BY(b) * OW * Ks * 2, (uint32_t)(BROWS(b) * OW) * Ks * 2))
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0; i < sbytes; i += 128) vst(zrow + i, z);
    /* slots: pad pixels zero; lanes past C zero too when the DMA writes only C lanes (the expand epilogue writes all Cp
     * lanes of every pixel, the old full zeroing of the expand slots is not needed) */
    if (C != Cp && !ex) {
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
    int loaded = ex ? IH : 0;                                     /* input rows issued so far (in order); expand: none */
    #define ISSUE(hi) ({ int _l = -1;                                                                               \
        for (; loaded <= (hi); loaded++) {                                                                          \
            uint8_t *d = slots + (size_t)(loaded % NS) * sbytes + (uint32_t)P * ips;                                 \
            const uint8_t *s = X + (size_t)loaded * xrow;                                                           \
            _l = C == Cp || cpt ? mbh_dma_1d(d, s, xrow) : mbh_dma_2d(d, s, (uint32_t)C * 2, (uint32_t)IW, ps, (uint32_t)C * 2); \
        } _l; })
    int odma[2] = {-1, -1}, adl[2] = {-1, -1}, skl[2] = {-1, -1}, lastin = -1;
    static int inslb[FD_MAXB];                                     /* DMA slot covering the input rows of band b */
    const int LD = hk2 ? 3 : 1;                                    /* bands of input rows ahead of the depthwise */
    for (int b = 0; b <= LD && b < nb && !ex; b++) { const int l = ISSUE(HI(b)); lastin = l >= 0 ? l : lastin; inslb[b] = lastin; }
    if (skip) { skl[0] = SKDMA(0); if (nb > 1) skl[1] = SKDMA(1); }
    if (skip) {
        mbh_dma_1d(Wsv, base + op->ip[20], wsb);
        mbh_dma_1d(bks, base + op->ip[21], (uint32_t)nt * 256);
    }
    int hdl = -1;
    if (hk2) hdl = mbh_dma_1d(hdv, base + op->out2, hdb);   /* diag tiles + banks (contiguous in the arena) */
    mbh_dma_1d(Wr, base + op->w, pwb);
    wpl = mbh_dma_1d(banks, base + op->bank, (uint32_t)nt * 256);
    if (head) wpl = mbh_dma_1d(hwv, base + op->ip[15], 256);
    #define TROWS(b) ((BY(b) * OW + BROWS(b) * OW + 31) / 32 - BY(b) * OW / 32)      /* tile rows covering band b */
    #define ADDMA(b, j) (tad ? mbh_dma_1d(ad[j], A + (size_t)(BY(b) * OW / 32) * ntk * T16, (uint32_t)TROWS(b) * ntk * T16) \
                             : mbh_dma_2d(ad[j], A + (size_t)BY(b) * OW * nrow, nrow, (uint32_t)(BROWS(b) * OW), ostr, nrow))
    if (add) adl[0] = ADDMA(0, 0);
    const uint64_t tq1 = mbh_qt();
    fx[1] += tq1 - tq0;
    HVX_Vector hw = z, hb = z;
    /* output column tiles computed: the real ones only (columns >= N are padding, never stored; columns are independent
     * in the GEMM). Expand: columns >= C feed the depthwise pad lanes (times zero weights), so they must be finite: their
     * C tiles are zeroed once and never written. HTP_FD_DBG bit 512: all padded columns as before. */
    const int allc = (op->ip[10] & 512) != 0;
    const int ntc = allc ? nt : (N + 31) / 32, ntec = allc ? nte : (C + 31) / 32;
    /* n2 bit 16: K tiles past the real K skipped (their products are +-0; checked bytewise on the full val set) */
    const int ktrim = (op->n2 >> 16) & 1;
    const int ktc = ktrim ? (C + 31) / 32 : kt, ktec = ktrim ? (Ke + 31) / 32 : kte, ktsc = ktrim ? (Ks + 31) / 32 : kts;
    if (ex && ntec < nte)
        for (int j = 0; j < 2; j++)
            for (uint32_t rt = 0; rt < npp / 32; rt++)
                for (int ct = ntec; ct < nte; ct++)
                    for (uint32_t i = 0; i < T16; i += 128) vst(ce[j] + ((size_t)rt * nte + ct) * T16 + i, z);
    /* two pixels per vector (C 32, opt-out HTP_FD_DBG bit 256): k-tile 1 of both tile buffers zero once */
    const int p2 = cpt && C == 32 && S == 1 && !(OW & 1) && op->ip[11] && !(op->ip[10] & 256);
    if (p2)
        for (int j = 0; j < 2; j++)
            for (uint32_t rt = 0; rt < MBp / 32; rt++)
                for (uint32_t i = 0; i < T16; i += 128) vst(tiles[j] + (rt * 2 + 1) * T16 + i, z);
    const int hwr = up && op->ip[11] && (op->ip[10] & 2048);    /* HTP_FD_DBG bit 2048: weights in registers (measured slower) */
    const fdu_fn ufn = p2 ? g_fd_units_p2[act] : hwr ? g_fd_units_h[act] : cpt ? g_fd_units_c[S == 2][act] : g_fd_units[op->ip[11] ? 0 : 1][up ? 4 : (K == 5) * 2 + (S == 2)][act];
    const int nw = mbh_nworkers();
    const int xw = up ? OW / 2 : OW;
    int segw = xw, nseg = 1;
    if (segq > 0 && segq < xw) { segw = up ? ((segq / 2 + 1) & ~1) : (segq + 3) & ~3; if (segw < 4) segw = 4; nseg = (xw + segw - 1) / segw; }
    if (nseg > 1 && (nseg - 1) * segw >= xw) nseg--;
    fdw_ctx dc[2];
    fdep_ctx ec[2];
    for (int j = 0; j < 2; j++) {
        fdw_ctx c = {wv, wv + (size_t)ncv * nwv * 128, zrow, slots, NULL, sbytes, ps, NS, IH, P, OW, ncv, nwv, 0, 0, 0, ufn, tiles[j], kt, ips};
        c.odd = OW & 1; c.nseg = nseg; c.segw = segw; c.xw = xw; c.ovc = !(op->ip[10] & 4096);
        dc[j] = c;
        fdep_ctx e = {Cb[j], os[j], add ? ad[j] : NULL, nt, 0, pact, ostr, hw, hb};
        e.cmp = 0; e.f32 = h32; e.tout = tout; e.tad = tad; e.ntc = ntc; e.gp0 = 0; e.ntk = ntk;
        e.Cs = skip ? Csb[j] : NULL;
        ec[j] = e;
    }
    /* expand stage contexts: chunk e = input rows (HI(e - 1), HI(e)] */
    fdpk_ctx pkx[2];
    fdes_ctx esx[2];
    #define CH0P(e) (pe[e])
    #define CHN(e) (pe[(e) + 1] - pe[e])
    /* step s: executor = expand HMX of chunk s + 3, pointwise HMX of band s; workers = expand pack s + 4, expand epilogue
     * s + 2, depthwise s + 1, skip pack s + 1, epilogue s - 1 (without expand only the last three) */
    const int s0 = ex ? -4 : hk2 ? -3 : -1;
    #define HKX(X) (2 * hk2 < BROWS(X) ? 2 * hk2 : BROWS(X))         /* rows of band X on HMX (the last ones) */
    if (hk2) mbh_dma_wait(hdl);
    uint64_t tpro = 0;
    for (int s = s0; s <= nb; s++) {
        fdcombo cb = {NULL, NULL, 0, 0, head};
        fdpk_ctx skp;
        fdhd_ctx hpc, hoc;
        const uint64_t ta = mbh_qt();
        if (!ex && s + LD >= 0) {                                    /* input rows: band s + LD resident, band s + LD + 1 issued */
            mbh_dma_wait(s + LD < nb ? inslb[s + LD] : lastin);
            if (s + LD + 1 < nb && s + LD + 1 > LD) { const int l = ISSUE(HI(s + LD + 1)); lastin = l >= 0 ? l : lastin; inslb[s + LD + 1] = lastin; }
        }
        if (hk2 && s + 3 >= 0 && s + 3 < nb) {                       /* pack the HMX rows' input windows of band s + 3 */
            const int X = s + 3, hx = HKX(X);
            fdhd_ctx q = {&dc[0], hpk[X & 1], NULL, NULL, BROWS(X) - hx, hx, nmb, nct, ncv, kt, OW, IW, act, BY(X)};
            hpc = q; cb.hp = &hpc; cb.nhp = (hx / 2) * 9 * nmb * ncv;
        }
        if (hk2 && s + 1 >= 0 && s + 1 < nb) {                       /* HMX results of band s + 1 into its A tiles */
            const int X = s + 1, hx = HKX(X);
            fdhd_ctx q = {&dc[0], NULL, hcv[X & 1], tiles[X & 1], BROWS(X) - hx, hx, nmb, nct, ncv, kt, OW, IW, act, BY(X)};
            hoc = q; cb.ho = &hoc; cb.nho = hx * nmb * ncv;
        }
        if (s == -1 && ex) mbh_dma_wait(wdl);                       /* depthwise weights (non-expand: waited with the rows) */
        if (s == 0) {                                                /* pointwise / skip / head weights */
            mbh_dma_wait(wpl);
            if (head) {
                hw = vld(hwv); hb = Q6_Vh_vsplat_R(*(const uint16_t *)(hwv + 128));
                ec[0].hw = ec[1].hw = hw; ec[0].hb = ec[1].hb = hb;
            }
        }
        if (ex && tin && s + 3 >= 0 && s + 3 < nb && CHN(s + 3) > 0) mbh_dma_wait(s + 3 == 0 ? xel0 : xel1);   /* A tiles = xe */
        if (ex && !tin && s + 4 >= 0 && s + 4 < nb && CHN(s + 4) > 0) {
            const int e = s + 4;
            mbh_dma_wait(e == 0 ? xel0 : xel1);
            fdpk_ctx q = {xe + (size_t)CH0P(e) * Ke * 2, (uint32_t)Ke * 2, te[e & 1], kte, (CHN(e) + 1) / 2, kte / 2};
            pkx[e & 1] = q;
            cb.pk2 = &pkx[e & 1]; cb.np2 = (q.npair + g_fdu_pk - 1) / g_fdu_pk;
        }
        if (ex && s + 2 >= 0 && s + 2 < nb && CHN(s + 2) > 0) {
            const int e = s + 2;
            fdes_ctx q = {ce[e & 1], slots, sbytes, ps, P, IW, nte, acte, CH0P(e), (CHN(e) + 1) / 2, CH0P(e) + CHN(e)};
            esx[e & 1] = q;
            cb.es = &esx[e & 1]; cb.nes = (q.npair + g_fdu_ep - 1) / g_fdu_ep;
        }
        if (s + 1 >= 0 && s + 1 < nb) {
            const int rows = BROWS(s + 1);
            fdw_ctx *d = &dc[(s + 1) & 1];
            d->y0 = BY(s + 1); d->R = rows; d->nunits = (rows - (hk2 ? HKX(s + 1) : 0)) * ncv * nseg;
            atomic_store(&d->next, 0);
            cb.dw = d; cb.nd = d->nunits;
            if (skip && !tsk) {
                mbh_dma_wait(skl[(s + 1) & 1]);
                fdpk_ctx t = {sst[(s + 1) & 1], (uint32_t)Ks * 2, stl[(s + 1) & 1], kts, (rows * OW + 1) / 2, kts / 2};
                skp = t;
                cb.pk = &skp; cb.np = (skp.npair + g_fdu_pk - 1) / g_fdu_pk;
            }
        }
        if (s >= 1) {
            const int rows = BROWS(s - 1), Mb = rows * OW, jj = (s - 1) & 1;
            fdep_ctx *e = &ec[jj];
            e->npair = (Mb + 1) / 2;
            e->gp0 = BY(s - 1) * OW / 2;
            if (adl[jj] >= 0) mbh_dma_wait(adl[jj]);
            if (odma[jj] >= 0) mbh_dma_wait(odma[jj]);
            cb.ep = e;
            cb.ne = op->ip[10] & 32 ? 0 : head ? (e->npair + 31) / 32 : (e->npair + g_fdu_ep - 1) / g_fdu_ep;
        }
        const int nj = cb.nd + cb.ne + cb.np + cb.nes + cb.np2 + cb.nhp + cb.nho;
        atomic_store(&cb.next, 0);
        if (nj) mbh_launch(fdcombo_task, &cb, nw);
        const uint64_t t0 = mbh_qt();
        if (ex && s + 3 >= 0 && s + 3 < nb && CHN(s + 3) > 0) {
            const int e = s + 3, nrt = (CHN(e) + 31) / 32;
            for (int ct = 0; ct < ntec; ct++) {
                fd_hmx_bias(bke + (size_t)ct * 256);
                for (int rt = 0; rt < nrt; rt++)
                    fd_hmx_tile(tin ? xe + (size_t)(CH0P(e) / 32 + rt) * kae * T16 : te[e & 1] + (size_t)rt * kte * T16, We + (size_t)ct * kte * T16, ktec,
                                ce[e & 1] + ((size_t)rt * nte + ct) * T16);
            }
            __asm__ volatile("syncht\n" ::: "memory");
        }
        const uint64_t tx = mbh_qt();
        if (tsk && s >= 0 && s < nb) mbh_dma_wait(skl[s & 1]);          /* the band's skip A tiles (DMA, no pack) */
        if (s >= 0 && s < nb && !(op->ip[10] & 8)) {
            const int nrt = (BROWS(s) * OW + 31) / 32, j = s & 1;
            for (int ct = 0; ct < ntc; ct++) {
                fd_hmx_bias(banks + (size_t)ct * 256);
                for (int rt = 0; rt < nrt; rt++)
                    fd_hmx_tile(tiles[j] + (size_t)rt * kt * T16, Wr + (size_t)ct * kt * T16, ktc, Cb[j] + ((size_t)rt * nt + ct) * T16);
            }
            if (skip)
                for (int ct = 0; ct < ntc; ct++) {
                    fd_hmx_bias(bks + (size_t)ct * 256);
                    for (int rt = 0; rt < nrt; rt++)
                        fd_hmx_tile(stl[j] + (size_t)rt * kas * T16, Wsv + (size_t)ct * kts * T16, ktsc, Csb[j] + ((size_t)rt * nt + ct) * T16);
                }
            __asm__ volatile("syncht\n" ::: "memory");
        }
        if (hk2 && s + 2 >= 0 && s + 2 < nb) {                       /* HMX depthwise rows of band s + 2 */
            const int X = s + 2, hx = HKX(X), r0 = BROWS(X) - hx;
            const uint8_t *A[9], *Wt[9];
            for (int ct = 0; ct < nct; ct++) {
                fd_hmx_bias(hdv + (size_t)nct * 36 * T16 + (size_t)ct * 256);
                for (int rr = 0; rr < hx; rr++) {
                    const int py = (BY(X) + r0 + rr) & 1, jj = rr >> 1;
                    for (int px = 0; px < 2; px++)
                        for (int mb = 0; mb < nmb; mb++) {
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    A[a * 3 + b] = hpk[X & 1] + ((size_t)((((jj * 3 + a) * 3 + b) * nmb + mb) * nct + ct)) * T16;
                                    Wt[a * 3 + b] = hdv + ((size_t)ct * 36 + (py * 2 + px) * 9 + a * 3 + b) * T16;
                                }
                            fd_hmx_dw9(A, Wt, hcv[X & 1] + ((size_t)(((rr * 2 + px) * nmb + mb) * nct + ct)) * T16);
                        }
                }
            }
            __asm__ volatile("syncht\n" ::: "memory");
        }
        const uint64_t t1 = mbh_qt();
        if (nj) mbh_join(fdcombo_task, &cb);
        const uint64_t t2 = mbh_qt();
        if (skip && s >= 0 && s + 2 < nb) skl[s & 1] = SKDMA(s + 2);  /* staging s & 1 was packed in step s - 1 */
        if (add && s >= 0 && s + 1 < nb)                              /* ad[(s + 1) & 1] is free once epilogue s - 1 is done */
            adl[(s + 1) & 1] = ADDMA(s + 1, (s + 1) & 1);
        if (s >= 1) {
            const int y0 = BY(s - 1), Mb = BROWS(s - 1) * OW, jj = (s - 1) & 1;
            if (tout) {                                               /* whole covered tile rows; partial edge rows per column */
                const int p0 = y0 * OW, p1 = p0 + Mb, t0 = p0 / 32, t1 = (p1 + 31) / 32, full1 = p1 >= OH * OW || !(p1 & 31);
                const uint32_t TR = (uint32_t)ntk * T16;
                int a = t0, bnd = full1 ? t1 : t1 - 1;
                if (p0 & 31) {                                         /* first tile row from pair (p0 & 31) / 2 */
                    const int q0 = (p0 & 31) >> 1, q1 = t1 - t0 == 1 && !full1 ? ((p1 & 31) + 1) >> 1 : 16;
                    for (int ct = 0; ct < ntk; ct++)
                        odma[jj] = mbh_dma_1d(Y + (size_t)t0 * TR + (size_t)ct * T16 + q0 * 128, os[jj] + (size_t)ct * T16 + q0 * 128, (uint32_t)(q1 - q0) * 128);
                    a = t0 + 1;
                    if (t1 - t0 == 1) bnd = a;
                }
                if (bnd > a) odma[jj] = mbh_dma_1d(Y + (size_t)a * TR, os[jj] + (size_t)(a - t0) * TR, (uint32_t)(bnd - a) * TR);
                if (!full1 && t1 - 1 >= a && !(t1 - t0 == 1 && (p0 & 31))) {   /* last tile row up to pair (p1 & 31) / 2 */
                    const int q1 = ((p1 & 31) + 1) >> 1;
                    for (int ct = 0; ct < ntk; ct++)
                        odma[jj] = mbh_dma_1d(Y + (size_t)(t1 - 1) * TR + (size_t)ct * T16, os[jj] + (size_t)(t1 - 1 - t0) * TR + (size_t)ct * T16, (uint32_t)q1 * 128);
                }
            } else
            odma[jj] = head ? mbh_dma_1d(Y + (size_t)y0 * OW * hb_, os[jj], (uint32_t)Mb * hb_)
                            : mbh_dma_2d(Y + (size_t)y0 * OW * nrow, os[jj], nrow, (uint32_t)Mb, nrow, ostr);
        }
        if (s < 0) tpro += t2 - ta;                                  /* fill steps */
        else { fx[5] += t2 - ta; fx[6] += t1 - tx; fx[7] += t2 - t1; g_f16stat[5] += t2 - t0; g_f16stat[7] += t1 - t0; }
        fx[3] += tx - t0;
    }
    fx[4] += tpro;
    fx[12] = (uint64_t)nb;
    #undef HI
    #undef HIy
    #undef ISSUE
    #undef BROWS
    #undef BY
    #undef SKDMA
    #undef TROWS
    #undef ADDMA
    #undef CH0P
    #undef CHN
    #undef HKX
    mbh_dma_drain();
    fx[0] += mbh_qt() - tq0;
    if (g_fdxn < FDX_N) g_fdxn++;
    g_fdwst = 0;
    return 0;
}

/* ---------------- MBH_FDSTEM (59): the stem conv 3x3 / s2 / p1, IC 3 -> OC <= 32, fp32 NCHW input, NHWC binary16 out ----
 * The input cast and the im2col (K = 27) are built in VTCM: per output row and 64-pixel segment, the 27 column vectors
 * (even / odd deal of each input row, kw = 0 shifted by one pixel) are transposed by a 5-round word-shuffle network into
 * HMX activation tiles (pixel x k); one HMX tile product per 32 pixels with the stem LIN16's first weight tile and bias
 * bank; unpack (vdeal) + act (relu6) gives NHWC rows. ip[0] IH, ip[1] IW (input, even), ip[2] act; in0 x f32 [3][IH][IW];
 * w / bank = the stem linear's tiles / banks; out0 y [IH/2 * IW/2][32]. */
typedef struct { const uint8_t *xin; uint8_t *tiles, *C, *out; int IH, IW, OW, nseg, act; atomic_int next; int y0; } fdst_ctx;
static void fdst_build_row(fdst_ctx *c, int oy, int yr);
static void fdst_build(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdst_ctx *c = vc;
    const int OH = c->IH / 2;
    for (;;) {
        const int oy = atomic_fetch_add(&c->next, 1);
        if (oy >= OH) break;
        fdst_build_row(c, oy, oy);
    }
}
/* the columns of output row oy into tile row slot yr */
static void fdst_build_row(fdst_ctx *c, int oy, int yr)
{
    {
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
            uint8_t *t = c->tiles + ((size_t)yr * c->nseg * 2 + sg * 2) * T16;
            for (int j = 0; j < 16; j++) { vst(t + j * 128, v[j]); vst(t + T16 + j * 128, v[16 + j]); }
        }
    }
}
static void fdst_unpack_row(fdst_ctx *c, int oy)
{
    const int nt = c->nseg * 2;
    {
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
static void fdst_unpack(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdst_ctx *c = vc;
    const int OH = c->IH / 2;
    for (;;) {
        const int oy = atomic_fetch_add(&c->next, 1);
        if (oy >= OH) break;
        fdst_unpack_row(c, oy);
    }
}
static int fdstem_pipe(const mbh_op *op, uint8_t *base, int RB);
static int fdstem_op(const mbh_op *op, uint8_t *base)
{
    if (op->n0 > 0) return fdstem_pipe(op, base, op->n0);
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

/* stem, pipelined (n0 = output rows per band, 0: the serial version above): step s = HMX of band s on the executor,
 * column build of band s + 1 and unpack of band s - 1 on the workers; input rows DMA'd two bands ahead, output per band.
 * Same products / sums / conversions per element as fdstem_op. */
typedef struct { fdst_ctx *bd, *un; int nbd, nun; atomic_int next; } fdst_combo;
static void fdst_build_row(fdst_ctx *c, int oy, int yr);
static void fdst_unpack_row(fdst_ctx *c, int yr);
static void fdst_combo_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    fdst_combo *x = vc;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u < x->nbd) fdst_build_row(x->bd, x->bd->y0 + u, u);
        else if (u < x->nbd + x->nun) fdst_unpack_row(x->un, u - x->nbd);
        else break;
    }
}
static int fdstem_pipe(const mbh_op *op, uint8_t *base, int RB)
{
    const int IH = op->ip[0], IW = op->ip[1], act = op->ip[2], OH = IH / 2, OW = IW / 2, nseg = (OW + 63) / 64, ntr = nseg * 2;
    if ((IW & 31) || (IH & 1) || OW > 128) return AEE_EBADPARM;
    if (RB > OH) RB = OH;
    const uint32_t xb = (uint32_t)3 * IH * IW * 4, tb = (uint32_t)RB * ntr * T16, ob = (uint32_t)RB * OW * 64;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *xin = V + off; off = al(off + xb, 2048);
    uint8_t *tiles[2], *Cb[2], *ost[2];
    for (int j = 0; j < 2; j++) {
        tiles[j] = V + off; off = al(off + tb, 2048);
        Cb[j] = V + off; off = al(off + tb, 2048);
        ost[j] = V + off; off = al(off + ob, 2048);
    }
    uint8_t *W = V + off; off = al(off + T16, 2048);
    uint8_t *bk = V + off; off = al(off + 256, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const int nb = (OH + RB - 1) / RB;
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    int hi = -1, lin = -1;                                   /* input rows issued: 0 .. hi (all three planes), last descriptor */
    #define SROWS(b) (OH - (b) * RB < RB ? OH - (b) * RB : RB)
    #define SIN(b) ({ int _h = 2 * ((b) * RB + SROWS(b)) - 1 + 1; _h = _h >= IH ? IH - 1 : _h; int _l = -1;                     \
        if (_h > hi) { for (int ic = 0; ic < 3; ic++) {                                                                       \
            const size_t o = ((size_t)ic * IH + hi + 1) * IW * 4;                                                              \
            _l = mbh_dma_1d(xin + o, X + o, (uint32_t)(_h - hi) * IW * 4); } hi = _h; lin = _l; } _l >= 0 ? _l : lin; })
    int inl[2] = {-1, -1}, odl[2] = {-1, -1};
    inl[0] = SIN(0);
    mbh_dma_1d(W, base + op->w, T16);
    const int wl = mbh_dma_1d(bk, base + op->bank, 256);
    if (nb > 1) inl[1] = SIN(1);
    const int nw = mbh_nworkers();
    fdst_ctx bc[2], uc[2];
    for (int j = 0; j < 2; j++) {
        fdst_ctx c = {xin, tiles[j], Cb[j], ost[j], IH, IW, OW, nseg, act};
        bc[j] = c; uc[j] = c;
    }
    for (int s = -1; s <= nb; s++) {
        fdst_combo cb = {NULL, NULL, 0, 0};
        if (s + 1 < nb) {
            mbh_dma_wait(inl[(s + 1) & 1]);
            fdst_ctx *c = &bc[(s + 1) & 1];
            c->y0 = (s + 1) * RB;
            cb.bd = c; cb.nbd = SROWS(s + 1);
        }
        if (s >= 1) {
            const int j = (s - 1) & 1;
            if (odl[j] >= 0) mbh_dma_wait(odl[j]);
            cb.un = &uc[j]; cb.nun = SROWS(s - 1);
        }
        atomic_store(&cb.next, 0);
        if (cb.nbd + cb.nun) mbh_launch(fdst_combo_task, &cb, nw);
        if (s == 0) { mbh_dma_wait(wl); fd_hmx_bias(bk); }
        if (s >= 0 && s < nb) {
            uint8_t *t = tiles[s & 1], *Cc = Cb[s & 1];
            for (int i = 0; i < SROWS(s) * ntr; i++) fd_hmx_tile(t + (size_t)i * T16, W, 1, Cc + (size_t)i * T16);
            __asm__ volatile("syncht\n" ::: "memory");
        }
        if (cb.nbd + cb.nun) mbh_join(fdst_combo_task, &cb);
        if (s >= 0 && s + 2 < nb) inl[(s + 2) & 1] = SIN(s + 2);   /* the slot of band s (waited) is free */
        if (s >= 1) {
            const int j = (s - 1) & 1;
            odl[j] = mbh_dma_1d(Y + (size_t)(s - 1) * RB * OW * 64, ost[j], (uint32_t)SROWS(s - 1) * OW * 64);
        }
    }
    #undef SROWS
    #undef SIN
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
