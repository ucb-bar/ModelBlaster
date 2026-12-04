/* VTCM-resident static W8A8 CNN kinds (opt-in plan variant, REPORT 16g): q8 subkinds 32.. (MBH_Q8 dispatches here).
 * Plans come from harness_hexagon/cnn/cnn_plan.py, which lays out the whole VTCM (weights, LUTs, banks, activation
 * planes) and writes per-op descriptors (int32 words in the op's packed data, DDR). Numerics: cnn/cnn_q.py (the
 * bit-exact integer model the board output is compared with).
 *
 * Activation plane: uint8 [padded pixel][32 lanes], pixel p = (y + 1) Wp + (x + 1), A0 = address of p = Wp + 1
 * (2048-aligned). Conv: o-space o = y Wp + x (x < Wp, the two garbage columns land on pads and are rewritten);
 * k-tile i of row tile r = 64 pixel rows of 32 bytes at items[i] + 64 r * 32, packed into the HMX activation layout;
 * HMX output tile (r, c) -> out plane c at A0 + 2048 r (in place), then the LUT (silu) and the pad fix. */
#pragma clang fp contract(off)
#include <stdlib.h>
#include <math.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_cnn_hvx.h"

int mbh_cnn(const mbh_op *op, uint8_t *base);

enum { SUB_LOAD = 32, SUB_IN, SUB_CONV, SUB_S2D, SUB_ADD, SUB_POOL, SUB_UP2, SUB_OUT, SUB_HEAD };
enum { SUB_FILL = 46, SUB_OUTP = 47 };   /* vq-fd-small (cnn_plan.py --live): pad re-init, row-pitched graph output */
enum { SUB_WPF = 48, SUB_SPILL = 49, SUB_RESTORE = 50 };   /* vq-yolo-htp (format 4): weight-stream issue; group cuts */
#define VT(off) (g_vtcm + (uint32_t)(off))
#define CT_SAT 0x8000u
#define CT_WRAPK 0x8003u
#define CT_WRAP 0x8002u

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }

/* ---------------- LOAD (and debug dump) ---------------- */
static int32_t g_cnn_id;
#define CNN_FMT 3                        /* 3: conv d[13] bit 1 = phase-plane scatter table after the items (S2D folded),
                                            bit 2 = residual-add table after that (ADD folded) */
#define CNN_FMT4 4                       /* vq-yolo-htp: + conv d[13] bit 3 = ext block after those tables:
                                            R (pack ring rows), ticket (own weight-stream request, -1 none),
                                            npf {VTCM dst, LOAD-data src offset, bytes} x npf (requests issued at op start);
                                            WPF op (subkind 48): npf {dst, src, bytes} x npf */
/* weight stream (format 4): requests go on the executor's UDMA chain in plan order; request k of an inference = ticket k
 * (LOAD resets the count), g_cnn_tk[k] = its descriptor slot, waited for by the conv that owns it */
#define CNN_MAXTK 1024
static int g_cnn_tk[CNN_MAXTK];
static int g_cnn_ntk;
static uint8_t *g_cnn_wsrc;              /* LOAD op data in DDR: constants image, then the streamed weight tiles */
uint64_t g_cnn_wstat[4];                 /* 0 ticks the HMX thread waited for its weights, 1 requests, 2 bytes, 3 waits > ~1 us */
/* group cuts (format 4): a group LOAD (ip[6] == 2) that has to reload the constants means another graph owned VTCM since
 * the previous group: the planes live across the cut (spilled to DDR by the previous group's SPILL, asynchronously; the
 * VTCM owner change drained that DMA) and the weights already issued for this group are restored by RESTORE. */
static int g_cnn_lost;
uint64_t g_cnn_cstat[4];                 /* 0 spills, 1 spill bytes, 2 restores done (lost), 3 restores skipped */
static uint32_t g_cnn_tscr;
static uint64_t g_cnn_t0;                /* LOAD time stamp: counter 14 = LOAD start -> end of the last output op */              /* per-thread VTCM scratch: g_cnn_tscr + w * CNN_TSCR (set by LOAD, ip[3]) */
#define CNN_TSCR 32768u
static inline HVX_Vector *tscr(int w) { return (HVX_Vector *)VT(g_cnn_tscr + (uint32_t)w * CNN_TSCR); }
static unsigned g_cnn_rctx;
static uint8_t *g_cnn_vt;
void mbh_cnn_forget(void) { g_cnn_id = -2147483647 - 1; g_cnn_vt = NULL; }   /* vq-rt: VTCM owner changed (mbhtp_vown.c) */
uint64_t g_cnn_stat[8];                  /* 0 loads */
extern uint64_t g_q8stat[16];            /* 8..15: cnn phase ticks (HTP_Q8STAT=1 with --prof) */
#define ST(i, t0) (g_q8stat[i] += mbh_qt() - (t0))
#define STA(i, t0) __atomic_fetch_add(&g_q8stat[i], mbh_qt() - (t0), __ATOMIC_RELAXED)

static int cnn_load(const mbh_op *op, uint8_t *base)
{
    if (op->ip[1] == -1) {               /* dump VTCM [ip2, ip2 + ip3) -> out0 */
        mbh_dma_1d(base + op->out0, VT(op->ip[2]), (uint32_t)op->ip[3]);
        mbh_dma_drain();
        return 0;
    }
    /* descriptor format (LOAD ip[5]): 2 = conv output entries of 4 words (d13de4bc). Plans built before that carry 0
     * and would be misread op by op: refuse them instead of producing wrong outputs */
    if (op->ip[5] != CNN_FMT && op->ip[5] != CNN_FMT4) { FARF(ERROR, "mbhtp cnn: plan format %d, need %d / %d: rebuild the plan", op->ip[5], CNN_FMT, CNN_FMT4); return AEE_EVERSIONNOTSUPPORT; }
    g_cnn_tscr = (uint32_t)op->ip[3];
    g_cnn_wsrc = base + op->w;
    { extern int mbh_share_mode(void);         /* share mode (HTP_SHARE / ROS_HTP_SHARE): VTCM is re-acquired per range and
                                                  other processes use it in between, with the same address and context id:
                                                  nothing can be resident (vq-yolo-htp: per-process ROS nodes read stale constants) */
      if (mbh_share_mode()) mbh_cnn_forget(); }
    const int grp = op->ip[6] == 2;          /* format 4: LOAD at the start of a group (not of an inference) */
    if (!grp) { g_cnn_ntk = 0; g_cnn_t0 = mbh_qt(); g_cnn_lost = 0; }
    /* L2 prefetch of the following ops' table entries and descriptors (DDR; a cold miss per op costs ~0.3 us) */
    for (int k = 1; k <= op->ip[4]; k++) {
        const mbh_op *o = op + k;
        Q6_l2fetch_AR((void *)o, (128u << 16) | (128u << 8) | 2u);
        Q6_l2fetch_AR(base + o->w, (128u << 16) | (128u << 8) | 8u);
    }
    if (g_cnn_id != op->ip[1] || g_cnn_rctx != g_rctx || g_cnn_vt != g_vtcm) {
        if ((uint32_t)op->ip[2] > g_vtcm_size) return AEE_ENOMEMORY;
        const uint64_t tw = mbh_qt();
        mbh_dma_1d(g_vtcm, base + op->w, (uint32_t)op->ip[2]);
        mbh_dma_drain();
        g_q8stat[5] += mbh_qt() - tw;      /* "weights_wait": VTCM image (re)load; 0 once resident */
        g_cnn_id = op->ip[1];
        g_cnn_rctx = g_rctx;
        g_cnn_vt = g_vtcm;
        g_cnn_stat[0]++;
        if (grp) g_cnn_lost = 1;
    }
    return 0;
}
/* SPILL (format 4): n {VTCM offset, offset in the spill tensor (out0), bytes}: DDR copies of the planes live across a group
 * cut, left in flight (a VTCM owner change drains UDMA before the next owner runs) */
static int cnn_spill(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    for (int k = 0; k < d[0]; k++) {
        const int32_t *q = d + 1 + 3 * k;
        mbh_dma_1d(base + op->out0 + q[1], VT(q[0]), (uint32_t)q[2]);
        g_cnn_cstat[1] += (uint32_t)q[2];
    }
    g_cnn_cstat[0]++;
    return 0;
}
/* RESTORE (format 4): only when the group LOAD found VTCM taken: n {VTCM offset, spill tensor (in0) offset, bytes}, then
 * m {dst, LOAD-data src, bytes, ticket}: the weight requests issued before the cut for convs after it, issued again */
static int cnn_restore(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    if (!g_cnn_lost) { g_cnn_cstat[3]++; return 0; }
    const int n = d[0];
    for (int k = 0; k < n; k++) {
        const int32_t *q = d + 1 + 3 * k;
        mbh_dma_1d(VT(q[0]), base + op->in0 + q[1], (uint32_t)q[2]);
    }
    mbh_dma_drain();
    const int32_t *e = d + 1 + 3 * n;
    g_cnn_ntk = e[1 + 4 * e[0]];             /* this graph's request count at the cut (another cnn graph's LOAD reset it) */
    for (int k = 0; k < e[0]; k++) {
        const int32_t *q = e + 1 + 4 * k;
        if (q[3] < 0 || q[3] >= g_cnn_ntk) return AEE_EBADPARM;
        g_cnn_tk[q[3]] = mbh_dma_1d(VT(q[0]), g_cnn_wsrc + q[1], (uint32_t)q[2]);
    }
    g_cnn_lost = 0;
    g_cnn_cstat[2]++;
    return 0;
}

/* ---------------- IN: fp32 NCHW input -> quantized padded channels -> stem im2col plane ----------------
 * d: S OH OW Wp A0 stage qbuf qpitch mt [W]: input S x S, or S (rows) x d[9] (columns) when d[9] != 0 (vq-fd-small);
 * the stem output rows are built in blocks of 128 output pixels (Wp > 128: forest_dog 192 x 320, OW 160) */
typedef struct { const int32_t *d; int c; int sl[3]; atomic_int ready; uint64_t t0; } in_t;
/* 32 fp32 pixels from x0 -> words round(255 x) clamped to [0, 255] (zero past S) */
static inline __attribute__((always_inline)) HVX_Vector in_q32(const float *row, int x0, int S, HVX_Vector k255, HVX_Vector khalf,
                                                               HVX_Vector lo, HVX_Vector hi)
{
    if (x0 >= S) return Q6_V_vzero();
    HVX_Vector f = CU(row + x0);
    f = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, k255), khalf);
    HVX_Vector q = Q6_Vw_equals_Vsf(f);
    q = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, lo), hi);
    if (S - x0 < 32) q = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4 * (S - x0)), q, Q6_V_vzero());
    return q;
}
static void in_quant_task(void *vc, int w, int nw)
{
    const in_t *t = vc;
    const int32_t *d = t->d;
    const int S = d[0], SW = d[9] ? d[9] : d[0], qp = d[7];
    in_t *tm = (in_t *)vc;
    if (w == 0) {
        /* zero pad rows 0 and S + 1 of each channel (the region doubles as the output-0 stage) */
        for (int c = 0; c < 3; c++)
            for (int rr = 0; rr < 2; rr++) {
                uint8_t *z = VT(d[6]) + ((size_t)c * (S + 2) + (rr ? S + 1 : 0)) * qp;
                for (int i = 0; i < qp; i += 128) CV(z + i) = Q6_V_vzero();
            }
        for (int c = 0; c < 3; c++) { mbh_dma_wait(tm->sl[c]); atomic_store_explicit(&tm->ready, c + 1, memory_order_release); }
        g_q8stat[4] += mbh_qt() - tm->t0;  /* "dma_out_wait" slot: input DMA landed, from op start */
    }
    const HVX_Vector k255 = Q6_V_vsplat_R(0x437f0000), khalf = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector zero = Q6_V_vzero(), lo = Q6_V_vzero(), hi = Q6_V_vsplat_R(255);
    const int nv = (SW + 2 + 127) / 128;
    for (int rr = w; rr < 3 * S; rr += nw) {
        const int c = rr / S, r = rr - c * S;
        while (atomic_load_explicit(&tm->ready, memory_order_acquire) <= c) MBH_PAUSE(4);
        const float *row = (const float *)VT(d[5]) + ((size_t)c * S + r) * SW;
        uint8_t *qr = VT(d[6]) + ((size_t)c * (S + 2) + r + 1) * qp;
        HVX_Vector prev = zero;
        for (int k = 0; k < nv; k++) {
            HVX_Vector wv0 = in_q32(row, 128 * k, SW, k255, khalf, lo, hi);
            HVX_Vector wv1 = in_q32(row, 128 * k + 32, SW, k255, khalf, lo, hi);
            HVX_Vector wv2 = in_q32(row, 128 * k + 64, SW, k255, khalf, lo, hi);
            HVX_Vector wv3 = in_q32(row, 128 * k + 96, SW, k255, khalf, lo, hi);
            HVX_Vector h0 = Q6_Vh_vpacke_VwVw(wv1, wv0), h1 = Q6_Vh_vpacke_VwVw(wv3, wv2);
            HVX_Vector b = Q6_Vb_vpacke_VhVh(h1, h0);
            CV(qr + 128 * k) = Q6_V_valign_VVR(b, prev, 127);      /* shift right one byte: padded column 0 */
            prev = b;
        }
    }
}
static void in_i2c_task(void *vc, int w, int nw)
{
    const in_t *t = vc;
    const int32_t *d = t->d;
    const int S = d[0], OH = d[1], Wp = d[3], qp = d[7];
    uint8_t *A0 = VT(d[4]);
    const uint8_t *Q = VT(d[6]);
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *x = tscr(w), *tb = x + 32;
    uint64_t t0 = mbh_qt(); int cnt = 0;
    const int nblk = (Wp + 127) / 128;
    for (int u = w; u < OH * nblk; u += nw) {
        const int oy = u / nblk, bl = u - oy * nblk;
        cnt++;
        for (int k = 27; k < 32; k++) x[k] = zero;
        for (int c = 0; c < 3; c++)
            for (int kh = 0; kh < 3; kh++) {
                const uint8_t *qr = Q + ((size_t)c * (S + 2) + 2 * oy + kh) * qp + 256 * bl;
                HVX_VectorPair P = Q6_W_vdeal_VVR(CV(qr + 128), CV(qr), -1);
                HVX_Vector E = Q6_V_lo_W(P), O = Q6_V_hi_W(P);
                x[(kh * 3 + 0) * 3 + c] = E;
                x[(kh * 3 + 1) * 3 + c] = O;
                /* kw = 2 of output pixel 128 bl + 127 is the first column of the next block */
                x[(kh * 3 + 2) * 3 + c] = Q6_V_valign_VVR(bl + 1 < nblk ? CV(qr + 256) : zero, E, 1);
            }
        cnn_tr32x128_2p(x, tb);
        const HVX_Vector *y = x;
        uint8_t *dst = A0 + ((size_t)oy * Wp + 128 * bl) * 32;
        const int nb = imin(Wp - 128 * bl, 128) * 32;
        int g = 0;
        for (; (g + 1) * 128 <= nb; g++) CU(dst + 128 * g) = y[g];
        if (g * 128 < nb) cnn_vstn(dst + 128 * g, y[g], nb - g * 128);
    }
    (void)t0; (void)cnt;
}
static int cnn_in(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    const int S = d[0], SW = d[9] ? d[9] : d[0];
    in_t t;
    t.d = d; t.c = 0; t.t0 = mbh_qt();
    atomic_store(&t.ready, 0);
    int *sl = t.sl;
    for (int c = 0; c < 3; c++)
        sl[c] = mbh_dma_1d(VT(d[5]) + (size_t)c * S * SW * 4, base + op->in0 + (size_t)c * S * SW * 4, (uint32_t)(S * SW * 4));
    uint64_t a = mbh_qt();
    mbh_parallel(in_quant_task, &t, mbh_nworkers());
    a = mbh_qt();
    mbh_parallel(in_i2c_task, &t, mbh_nworkers());

    return 0;
}

/* ---------------- weight stream (format 4) ---------------- */
static int cnn_issue(const int32_t *e)
{
    const int n = e[0];
    for (int k = 0; k < n; k++) {
        const int32_t *q = e + 1 + 3 * k;
        if (g_cnn_ntk >= CNN_MAXTK || (uint32_t)q[0] + (uint32_t)q[2] > g_vtcm_size) return AEE_EBADPARM;
        g_cnn_tk[g_cnn_ntk++] = mbh_dma_1d(VT(q[0]), g_cnn_wsrc + q[1], (uint32_t)q[2]);
        g_cnn_wstat[1]++;
        g_cnn_wstat[2] += (uint32_t)q[2];
    }
    return 0;
}
static int cnn_wpf(const mbh_op *op, uint8_t *base)
{
    return cnn_issue((const int32_t *)(base + op->w));
}

/* ---------------- CONV ---------------- */
#define CV_CH 8                           /* k-tiles per pack unit */
#define CV_MAXU 4096
typedef struct {
    const int32_t *d, *outs, *items, *phs, *adds;
    int MT, kt, nct, mode, Wp, H, W, nb, npu, nunits, ch, fine, nofix, relu;
    int R, wslot;                        /* format 4: pack ring rows (R < MT: ring), weight-stream slot to wait for (-1 none) */
    int cm;                              /* format 4 (d[15] bit 1): natural row order, HMX :deep:cm, no unperm in the epilogue */
    const int32_t *pfe;                  /* UDMA pack: weight requests of this conv, issued in slices between pack chunks */
    int pfk;
    uint32_t pfo;
    int qd, kd, dnext;                   /* format 4 (d[15] bit 2, cm only): the first qd pack units of a row (kd k-tiles) are
                                            copied by VTCM -> VTCM UDMA issued by the HMX (executor) thread, the rest by HVX */
    int hch;                             /* format 4: k-tiles per HMX instruction (decoupled from the pack unit ch; HMX
                                            :deep costs ~31 ns + 3.4 ns per tile, probe atime: longer is cheaper) */
    uint8_t *gscr;                       /* mode 3 (16-bit input): group output tiles [MT][nct][group][lo/hi][2048] */
    uint8_t *wt, *bk, *pk;
    HVX_Vector t0, t1;
    int gen;
    uint64_t tb, tc, td;
    atomic_int pnext, lnext, hdone, ldone, fnext;
} cv_t;
static cv_t g_cv;
static atomic_int g_cvflag[CV_MAXU];

/* one k-tile: 64 pixel rows of 32 bytes at src (32-byte aligned) -> HMX activation tile at dst (2048-aligned); all
 * loads issued first from aligned addresses (valign for the 32 / 64 / 96 byte phases), so the loop has no
 * load-store ordering chain */
static inline __attribute__((always_inline)) void cv_pack_tile(uint8_t *restrict dst, const uint8_t *restrict src, const uint8_t *thr,
                                                                int cm)
{
    const uint32_t off = (uint32_t)(uintptr_t)src & 127u;
    const HVX_Vector *s = (const HVX_Vector *)((uintptr_t)src & ~(uintptr_t)127);
    HVX_Vector a[17], v[16];
#pragma unroll
    for (int k = 0; k < 16; k++) a[k] = s[k];
    if (off) {
        a[16] = s[16];
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = Q6_V_valign_VVR(a[k + 1], a[k], off);
    } else {
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = a[k];
    }
    if (thr) {
        const HVX_Vector T = CV(thr);
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = Q6_Vub_vmax_VubVub(v[k], T);
    }
    HVX_Vector *d = (HVX_Vector *)dst;
    if (cm) {                                /* format 4 cm: HMX :deep:cm reads [64 px][32 ch] row-major (probe 30d): a copy */
#pragma unroll
        for (int k = 0; k < 16; k++) d[k] = v[k];
        return;
    }
#pragma unroll
    for (int k = 0; k < 16; k += 2) cnn_rows2act2(v[k], v[k + 1], &d[k], &d[k + 1]);
}
static void cv_pack_unit(cv_t *c, int u)
{
    const int r = u / c->npu, j = u - r * c->npu;
    if (j < c->qd) { atomic_store_explicit(&g_cvflag[u], c->gen, memory_order_release); return; }   /* UDMA unit */
    const int i0 = j * c->ch, i1 = imin(i0 + c->ch, c->kt);
    for (int i = i0; i < i1; i++) {
        const int thr = c->items[2 * i + 1];
        if (c->cm) cv_pack_tile(c->pk + ((size_t)(r % c->R) * c->kt + i) * 2048, VT(c->items[2 * i]) + (size_t)r * 2048, thr ? VT(thr) : NULL, 1);
        else cv_pack_tile(c->pk + ((size_t)(r % c->R) * c->kt + i) * 2048, VT(c->items[2 * i]) + (size_t)r * 2048, thr ? VT(thr) : NULL, 0);
    }
    atomic_store_explicit(&g_cvflag[u], c->gen, memory_order_release);
}
/* 1: packed a unit, 0: none left, -1 (ring only): the next unit's ring slot is still read by HMX (row r - R) */
static int cv_try_pack(cv_t *c)
{
    int u;
    if (c->R >= c->MT) {
        u = atomic_fetch_add(&c->pnext, 1);
        if (u >= c->nunits) return 0;
    } else {
        u = atomic_load_explicit(&c->pnext, memory_order_relaxed);
        for (;;) {
            if (u >= c->nunits) return 0;
            const int r = u / c->npu;
            if (r >= c->R && atomic_load_explicit(&c->hdone, memory_order_acquire) < (r - c->R + 1) * c->nct) return -1;
            if (atomic_compare_exchange_weak_explicit(&c->pnext, &u, u + 1, memory_order_acq_rel, memory_order_relaxed)) break;
        }
    }
    uint64_t a = mbh_qt(); UT_XT(utp);
    cv_pack_unit(c, u); UT_XREC(utp);       /* unit trace: the executor's own packing inside its HMX span is HVX */
    STA(1, a);
    return 1;
}
/* pads of output tile r (pixels [64 r, 64 r + 64) of the o-space): the 2 garbage pixels per image row and the tail */
static inline void cnn_fixtile(uint8_t *A0, HVX_Vector pat, int H, int W, int Wp, int r)
{
    const int lo = 64 * r, hi = lo + 64;
    int y = (lo - W - 1) / Wp;
    if (y < 0) y = 0;
    for (; y < H; y++) {
        const int g = y * Wp + W;
        if (g >= hi) break;
        const int a = imax(g, lo), b = imin(g + 2, hi);
        if (b > a) cnn_vstn(A0 + (size_t)a * 32, pat, (b - a) * 32);
    }
    const int t0 = imax(H * Wp, lo);
    if (hi > t0) cnn_fill(A0 + (size_t)t0 * 32, pat, (hi - t0) * 32);
}
/* S2D folded into the producer (format 3): o-space pixels o0..o0+7 (o0 % 8 == 0; x0 / x1 = pixels o0..3 / o0+4..7,
 * row order restored) -> the four space-to-depth phase planes of the padded plane (ph: p0 of phases 00 01 10 11, phase
 * Wp). Padded pixel (Y, X) = (y + 1, x + 1) goes to phase (Y & 1, X & 1) at (Y >> 1, X >> 1). Only valid pixels are written:
 * the phase planes' pads keep the pad value of the image, which is what S2D copied from the source pads. */
static inline __attribute__((always_inline)) void cv_phase8(const int32_t *ph, int y, int x, int Wp, int H, int W, HVX_Vector x0, HVX_Vector x1)
{
    if (y >= H) return;
    HVX_VectorPair D = Q6_W_vdeal_VVR(x1, x0, -32);
    const HVX_Vector E = Q6_V_lo_W(D), O = Q6_V_hi_W(D);       /* E: x, x+2, x+4, x+6 (X odd) | O: x+1, ... (X even) */
    const int pWp = ph[4];
    if (x + 8 <= W) {
        const int Y = y + 1;
        uint8_t *b = g_vtcm + (size_t)((Y >> 1) * pWp + (x >> 1)) * 32;
        cnn_vstn2(b + (uint32_t)ph[2 * (Y & 1) + 1], E);  /* masked aligned stores (vmemu to VTCM is slow) */
        cnn_vstn2(b + (uint32_t)ph[2 * (Y & 1)] + 32, O);
        return;
    }
    for (int k = 0; k < 8; k++) {                       /* row end / garbage columns / next row: pixel by pixel */
        int yy = y, xx = x + k;
        if (xx >= Wp) { xx -= Wp; yy++; }
        if (yy >= H || xx >= W) continue;
        const int Y = yy + 1, X = xx + 1;
        const HVX_Vector v = Q6_V_vror_VR((k & 1) ? O : E, 32 * (k >> 1));
        cnn_vstn(g_vtcm + (uint32_t)ph[2 * (Y & 1) + (X & 1)] + (size_t)((Y >> 1) * pWp + (X >> 1)) * 32, v, 32);
    }
}
/* after HMX of row tile r: restore the pixel row order (cnn_unperm8) of every output tile, with the LUT for silu */
static void cv_lut_one(cv_t *c, int t)
{
    const int nu = c->MT * c->nct, np = c->mode == 2 ? 2 : 1;
    const int r = t / c->nct, j = t - r * c->nct;
    uint64_t a = mbh_qt();
    if (c->mode == 3) {                   /* p = vL + vH (mod 2^16), relu on int16, back to byte planes, row order restored */
        const uint8_t *g = c->gscr + (((size_t)r * c->nct + j) * 4) * 2048;
        HVX_Vector *plo = (HVX_Vector *)(VT(c->outs[4 * j]) + (size_t)r * 2048);
        HVX_Vector *phi = (HVX_Vector *)(VT(c->outs[4 * j + 1]) + (size_t)r * 2048);
        const HVX_Vector zero = Q6_V_vzero();
        for (int v = 0; v < 16; v += 2) {        /* named registers (arrays spill to the DDR stack) */
#define L16(o_, LO, HI) do { \
                HVX_VectorPair L_ = Q6_W_vshuff_VVR(CV(g + 2048 + (o_)), CV(g + (o_)), -1); \
                HVX_VectorPair H_ = Q6_W_vshuff_VVR(CV(g + 3 * 2048 + (o_)), CV(g + 2 * 2048 + (o_)), -1); \
                HVX_Vector s0_ = Q6_Vh_vadd_VhVh(Q6_V_lo_W(L_), Q6_V_lo_W(H_)), s1_ = Q6_Vh_vadd_VhVh(Q6_V_hi_W(L_), Q6_V_hi_W(H_)); \
                if (c->relu) { s0_ = Q6_Vh_vmax_VhVh(s0_, zero); s1_ = Q6_Vh_vmax_VhVh(s1_, zero); } \
                HVX_VectorPair D_ = Q6_W_vdeal_VVR(s1_, s0_, -1); \
                LO = Q6_V_lo_W(D_); HI = Q6_V_hi_W(D_); } while (0)
            HVX_Vector lo0, hi0, lo1, hi1;
            L16(128 * v, lo0, hi0);
            L16(128 * (v + 1), lo1, hi1);
#undef L16
            cnn_unperm8(lo0, lo1, &plo[v], &plo[v + 1]);
            cnn_unperm8(hi0, hi1, &phi[v], &phi[v + 1]);
        }
        STA(3, a);
        if (atomic_fetch_add(&c->ldone, 1) == nu - 1) c->tc = mbh_qt();
        return;
    }
    const int32_t *ph = c->phs && c->phs[5 * j + 4] ? c->phs + 5 * j : NULL;
    const int32_t *ad = c->adds && c->adds[7 * j + 1] ? c->adds + 7 * j : NULL;
    if (ph || ad) {                               /* mode 0 / 1 with the S2D of this plane and / or its residual add folded in */
        HVX_Vector *p = (HVX_Vector *)(VT(c->outs[4 * j]) + (size_t)r * 2048);
        cnn_addc ac;
        const HVX_Vector *sp = NULL;
        HVX_Vector *op = NULL;
        if (ad) {                                 /* ad: shortcut A0, out A0, out pat, coef, S1, S2, conv is operand a */
            const uint8_t *cf = VT(ad[3]);
            ac.mae = CV(cf); ac.mao = CV(cf + 128); ac.mbe = CV(cf + 256); ac.mbo = CV(cf + 384);
            ac.cee = CV(cf + 512); ac.ceo = CV(cf + 640); ac.coe = CV(cf + 768); ac.coo = CV(cf + 896);
            ac.s1 = ad[4]; ac.s2 = ad[5];
            sp = (const HVX_Vector *)(VT(ad[0]) + (size_t)r * 2048);
            op = (HVX_Vector *)(VT(ad[1]) + (size_t)r * 2048);
        }
        int py = (64 * r) / c->Wp, px = 64 * r - py * c->Wp;     /* o-space (y, x) of the pixel pair group, no divides in the loop */
        for (int v = 0; v < 16; v += 2) {
            HVX_Vector x0, x1;
            cnn_unperm8(p[v], p[v + 1], &x0, &x1);
            if (c->mode == 1) { x0 = cnn_lut(x0, c->t0, c->t1); x1 = cnn_lut(x1, c->t0, c->t1); }
            p[v] = x0; p[v + 1] = x1;
            if (ph) { cv_phase8(ph, py, px, c->Wp, c->H, c->W, x0, x1); px += 8; if (px >= c->Wp) { px -= c->Wp; py++; } }
            if (ad) {
                if (ad[6]) { op[v] = cnn_add(x0, sp[v], &ac); op[v + 1] = cnn_add(x1, sp[v + 1], &ac); }
                else { op[v] = cnn_add(sp[v], x0, &ac); op[v + 1] = cnn_add(sp[v + 1], x1, &ac); }
            }
        }
        STA(3, a);
        if (atomic_fetch_add(&c->ldone, 1) == nu - 1) c->tc = mbh_qt();
        return;
    }
    for (int q = 0; q < np; q++) {
        HVX_Vector *p = (HVX_Vector *)(VT(c->outs[4 * j + q]) + (size_t)r * 2048);
        if (c->cm) {                             /* natural row order already: only the LUT */
            if (c->mode == 1)
#pragma unroll 4
                for (int v = 0; v < 16; v++) p[v] = cnn_lut(p[v], c->t0, c->t1);
            continue;
        }
        if (c->mode == 1) {
#pragma unroll 2
            for (int v = 0; v < 16; v += 2) {
                HVX_Vector x0, x1;
                cnn_unperm8(p[v], p[v + 1], &x0, &x1);
                p[v] = cnn_lut(x0, c->t0, c->t1);
                p[v + 1] = cnn_lut(x1, c->t0, c->t1);
            }
        } else {
#pragma unroll 2
            for (int v = 0; v < 16; v += 2) {
                HVX_Vector x0, x1;
                cnn_unperm8(p[v], p[v + 1], &x0, &x1);
                p[v] = x0; p[v + 1] = x1;
            }
        }
    }
    STA(3, a);
    if (atomic_fetch_add(&c->ldone, 1) == nu - 1) c->tc = mbh_qt();
}
/* one restore / LUT unit if the next one's HMX tile is done (ring mode: workers blocked on a ring slot do these) */
static int cv_try_lut(cv_t *c)
{
    int t = atomic_load_explicit(&c->lnext, memory_order_relaxed);
    if (t >= c->MT * c->nct || atomic_load_explicit(&c->hdone, memory_order_acquire) <= t) return 0;
    if (!atomic_compare_exchange_strong_explicit(&c->lnext, &t, t + 1, memory_order_acq_rel, memory_order_relaxed)) return 0;
    cv_lut_one(c, t);
    return 1;
}
/* restore / LUT units in tile order, each after its HMX tile is done (workers pack first, then come here) */
static void cv_lut_units(cv_t *c)
{
    const int nu = c->MT * c->nct;
    for (;;) {
        const int t = atomic_fetch_add(&c->lnext, 1);
        if (t >= nu) return;
        while (atomic_load_explicit(&c->hdone, memory_order_acquire) <= t) MBH_PAUSE(4);
        cv_lut_one(c, t);
    }
}
/* pad fix units, once every output tile has been restored: (plane j, block of 8 image rows) + one tail unit per plane */
#define FX_R 8
static void cv_fix_units(cv_t *c)
{
    if (c->mode == 2 || (c->nofix && !c->adds)) return;
    const int nb = (c->H + FX_R - 1) / FX_R + 1, nu = nb * c->nct;
    for (;;) {
        const int u = atomic_fetch_add(&c->fnext, 1);
        if (u >= nu) return;
        while (atomic_load_explicit(&c->ldone, memory_order_acquire) < c->MT * c->nct) MBH_PAUSE(4);
        const int j = u / nb, b = u - j * nb;
        const int nq = c->mode == 3 ? 2 : 1;
        for (int q = 0; q < nq + 1; q++) {         /* mode 3: lo and hi byte planes; q = nq: folded add output */
            if (q < nq && c->nofix) continue;
            if (q == nq && !(c->adds && c->adds[7 * j + 1])) continue;
            uint8_t *A0 = q < nq ? VT(c->outs[4 * j + q]) : VT(c->adds[7 * j + 1]);
            const HVX_Vector pat = q < nq ? CV(VT(c->outs[4 * j + 2 + q])) : CV(VT(c->adds[7 * j + 2]));
            if (b == nb - 1) {
                const int t0 = c->H * c->Wp, n = c->MT * 64 - t0;
                if (n > 0) cnn_fill(A0 + (size_t)t0 * 32, pat, n * 32);
            } else {
                const int y1 = imin(c->H, (b + 1) * FX_R);
                for (int y = b * FX_R; y < y1; y++) cnn_vstn(A0 + ((size_t)y * c->Wp + c->W) * 32, pat, 64);
            }
        }
        c->td = mbh_qt();
    }
}
/* UDMA pack (format 4, d[15] bit 2): k-tile i of rows [a, b) = one 2D descriptor (2 KB rows: the plane is contiguous
 * along the o-space, so row r of tile i is items[i] + 2048 r; destination stride kt x 2 KB). Issued by the executor ahead
 * of the HMX: rows below r + R (ring slots whose previous row HMX has finished) and r + CV_DLA. g_cvdslot[row] = last
 * descriptor covering the row. */
#define CV_DLA 16
#define CV_DCH 8
static int g_cvdslot[CV_MAXU];
#define CV_WSLICE (64u << 10)
/* weight requests deferred by a UDMA-pack conv: up to `budget` bytes now (descriptors complete in order on the one chain,
 * so a 2 MB request issued at once would hold the pack copies behind it for ~40 us) */
static void cv_wslice(cv_t *c, uint32_t budget)
{
    if (!c->pfe) return;
    while (c->pfk < c->pfe[0] && budget) {
        const int32_t *q = c->pfe + 1 + 3 * c->pfk;
        const uint32_t n = imin((int)budget, (int)((uint32_t)q[2] - c->pfo));
        if (c->pfo == 0) g_cnn_ntk++;                          /* ticket of this request (plan order) */
        g_cnn_tk[g_cnn_ntk - 1] = mbh_dma_1d(VT(q[0]) + c->pfo, g_cnn_wsrc + q[1] + c->pfo, n);
        c->pfo += n;
        budget -= n;
        if (c->pfo == (uint32_t)q[2]) { c->pfk++; c->pfo = 0; g_cnn_wstat[1]++; g_cnn_wstat[2] += (uint32_t)q[2]; }
    }
    if (c->pfk >= c->pfe[0]) c->pfe = NULL;
}
static void cv_dma_issue(cv_t *c, int r)
{
    const int lim = imin(c->MT, imin(r + c->R, r + CV_DLA));
    while (c->dnext < lim) {
        const int a = c->dnext, b = imin(lim, a + (c->R < c->MT ? 1 : CV_DCH));
        int sl = -1;
        cv_wslice(c, CV_WSLICE);
        for (int i = 0; i < c->kd; i++)
            sl = mbh_dma_2d(c->pk + ((size_t)(a % c->R) * c->kt + i) * 2048, VT(c->items[2 * i]) + (size_t)a * 2048, 2048u,
                            (uint32_t)(b - a), (uint32_t)c->kt * 2048u, 2048u);
        for (int x = a; x < b; x++) g_cvdslot[x] = sl;
        c->dnext = b;
    }
}
static void cv_hmx(cv_t *c)
{
    const uint32_t orng = 0x3Fu << 5;
    const int kt = c->kt;
    for (int r = 0; r < c->MT; r++) {
        if (c->kd) cv_dma_issue(c, r);
        for (int j = 0; j < c->nct; j++) {
            const uint8_t *w0 = c->wt + (size_t)j * kt * 1024;
            __asm__ volatile("mxclracc\n" ::: "memory");
            if (c->hch != c->ch || c->cm) {     /* format 4: HMX instructions of hch k-tiles over pack units of ch */
                for (int i0 = 0; i0 < kt; i0 += c->hch) {
                    const int n = imin(c->hch, kt - i0);
                    if (j == 0) {
                        uint64_t a = mbh_qt();
                        if (i0 < c->kd) mbh_dma_wait(g_cvdslot[r]);
                        for (int q = imax(i0 / c->ch, c->qd); q <= (i0 + n - 1) / c->ch; q++)
                            while (atomic_load_explicit(&g_cvflag[r * c->npu + q], memory_order_acquire) != c->gen)
                                if (cv_try_pack(c) <= 0) MBH_PAUSE(4);
                        STA(0, a);
                    }
                    const uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * 1024u);
                    const uint8_t *ap = c->pk + ((size_t)(r % c->R) * kt + i0) * 2048, *wp = w0 + (size_t)i0 * 1024;
                    if (c->cm) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n"
                                                ::"r"(ap), "r"(ar), "r"(wp), "r"(wr) : "memory");
                    else __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                          ::"r"(ap), "r"(ar), "r"(wp), "r"(wr) : "memory");
                }
            } else
            for (int q = 0; q < c->npu; q++) {
                const int u = r * c->npu + q;
                if (j == 0) {
                    uint64_t a = mbh_qt();
                    while (atomic_load_explicit(&g_cvflag[u], memory_order_acquire) != c->gen)
                        if (cv_try_pack(c) <= 0) MBH_PAUSE(4);
                    STA(0, a);
                }
                const int i0 = q * c->ch, n = imin(c->ch, kt - i0);
                const uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * 1024u);
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(c->pk + ((size_t)(r % c->R) * kt + i0) * 2048), "r"(ar), "r"(w0 + (size_t)i0 * 1024), "r"(wr)
                                 : "memory");
            }
            const uint8_t *bk = c->bk + (size_t)j * c->nb * 256;
            if (c->mode == 2) {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[4 * j]) + (size_t)r * 2048), "r"(orng) : "memory");
                mbh_bias_bank(bk + 256);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[4 * j + 1]) + (size_t)r * 2048), "r"(orng) : "memory");
            } else {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[4 * j]) + (size_t)r * 2048), "r"(orng) : "memory");
            }
            if (c->fine) {
                __asm__ volatile("syncht\n" ::: "memory");
                atomic_store_explicit(&c->hdone, r * c->nct + j + 1, memory_order_release);
            }
        }
        if (!c->fine) {
            __asm__ volatile("syncht\n" ::: "memory");
            atomic_store_explicit(&c->hdone, (r + 1) * c->nct, memory_order_release);
        }
    }
}
static void cv_hmx16(cv_t *c)
{
    const uint32_t orng = 0x3Fu << 5;
    const int kt = c->kt, kh = kt / 2;
    for (int r = 0; r < c->MT; r++) {
        for (int q = 0; q < c->npu; q++) {
            const int u = r * c->npu + q;
            uint64_t a = mbh_qt();
            while (atomic_load_explicit(&g_cvflag[u], memory_order_acquire) != c->gen)
                if (cv_try_pack(c) <= 0) MBH_PAUSE(4);
            STA(0, a);
        }
        for (int j = 0; j < c->nct; j++) {
            const uint8_t *w0 = c->wt + (size_t)j * kh * 1024;
            for (int g = 0; g < 2; g++) {
                __asm__ volatile("mxclracc\n" ::: "memory");
                for (int i0 = 0; i0 < kh; i0 += 32) {
                    const int n = imin(32, kh - i0);
                    const uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * 1024u);
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                     ::"r"(c->pk + ((size_t)(r % c->R) * kt + g * kh + i0) * 2048), "r"(ar), "r"(w0 + (size_t)i0 * 1024),
                                       "r"(wr) : "memory");
                }
                const uint8_t *bk = c->bk + ((size_t)j * 4 + 2 * g) * 256;
                uint8_t *o = c->gscr + ((((size_t)r * c->nct + j) * 2 + g) * 2) * 2048;
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
                mbh_bias_bank(bk + 256);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + 2048), "r"(orng) : "memory");
            }
            if (c->fine) {
                __asm__ volatile("syncht\n" ::: "memory");
                atomic_store_explicit(&c->hdone, r * c->nct + j + 1, memory_order_release);
            }
        }
        if (!c->fine) {
            __asm__ volatile("syncht\n" ::: "memory");
            atomic_store_explicit(&c->hdone, (r + 1) * c->nct, memory_order_release);
        }
    }
}
static void cv_task(void *vc, int w, int nw)
{
    cv_t *c = vc;
    (void)nw;
    if (w == 0) {
        uint64_t a = mbh_qt();
        if (c->wslot >= 0) {                     /* format 4: this conv's streamed weights (packing has started meanwhile) */
            mbh_dma_wait(c->wslot);
            const uint64_t e = mbh_qt();
            g_cnn_wstat[0] += e - a;
            g_cnn_wstat[3] += e - a > 19;
            g_q8stat[5] += e - a;                /* "weights_wait" (HTP_Q8STAT): also the streamed conv weights */
            a = e;
        }
        UT_HOPEN(); if (c->mode == 3) cv_hmx16(c); else cv_hmx(c); UT_HCLOSE(); STA(2, a); c->tb = mbh_qt();
        cv_wslice(c, 0xFFFFFFFFu);               /* UDMA pack: the rest of the deferred weight requests */
    }
    else for (;;) {
        const int k = cv_try_pack(c);
        if (k > 0) continue;
        if (k == 0) break;
        if (!cv_try_lut(c)) MBH_PAUSE(4);
    }
    cv_lut_units(c);
    cv_fix_units(c);
}
/* rewrite the pads an o-space write covered: per image row the 2 garbage pixels, then everything after the last row */
static void cnn_fixpads(uint8_t *A0, HVX_Vector pat, int H, int W, int Wp, int nwritten)
{
    for (int y = 0; y < H; y++) cnn_vstn(A0 + ((size_t)y * Wp + W) * 32, pat, 64);
    const int t0 = H * Wp;
    if (nwritten > t0) cnn_fill(A0 + (size_t)t0 * 32, pat, (nwritten - t0) * 32);
}
static int cnn_conv(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    cv_t *c = &g_cv;
    c->d = d;
    c->MT = d[0]; c->kt = d[1]; c->nct = d[2]; c->mode = d[3]; c->Wp = d[4]; c->H = d[5]; c->W = d[6];
    c->wt = VT(d[7]); c->bk = VT(d[8]); c->nb = d[10];
    if (c->mode == 1) { c->t0 = CV(VT(d[9])); c->t1 = CV(VT(d[9] + 128)); }
    c->pk = VT(d[12]);
    c->outs = d + 16;
    c->items = d + 16 + 4 * c->nct;
    c->gscr = VT(d[14]);
    c->relu = d[15];
    c->ch = imax(1, imin(CV_CH, (c->MT * c->kt + 11) / 12));
    c->npu = (c->kt + c->ch - 1) / c->ch;
    c->fine = c->MT * c->nct <= 16;
    c->nofix = d[13] & 1;                      /* no consumer reads the pads of these planes */
    c->phs = (d[13] & 2) ? d + 16 + 4 * c->nct + 2 * c->kt : NULL;   /* folded S2D: 5 words per output plane */
    c->adds = (d[13] & 4) ? d + 16 + 4 * c->nct + 2 * c->kt + ((d[13] & 2) ? 5 * c->nct : 0) : NULL;  /* folded add: 7 words per plane */
    c->nunits = c->MT * c->npu;
    if (c->nunits > CV_MAXU) return AEE_EBADPARM;
    c->R = c->MT;
    c->wslot = -1;
    c->hch = c->ch;
    c->cm = 0;
    if ((d[13] & 8) && c->mode != 3 && d[14] > 0) c->hch = imin(32, d[14]);   /* format 4: d[14] = HMX k-tiles per instruction */
    if ((d[13] & 8) && c->mode != 3 && (d[15] & 2)) {                        /* format 4: d[15] bit 1 = cm natural layout */
        if (d[13] & 6) return AEE_EBADPARM;                                   /* not with the folded S2D / add epilogues */
        c->cm = 1;
        c->hch = imin(32, d[14] > 0 ? d[14] : c->ch);                         /* the hch loop has the :deep:cm form */
    }
    c->qd = c->kd = c->dnext = 0;
    c->pfe = NULL;
    if (c->cm && (d[15] & 4) && (d[15] >> 8) > 0 && c->MT <= CV_MAXU) {    /* UDMA pack of the first d[15] >> 8 k-tiles */
        c->qd = imin(c->npu, ((d[15] >> 8) + c->ch - 1) / c->ch);
        c->kd = imin(c->kt, c->qd * c->ch);
        for (int i = 0; i < c->kd; i++)
            if (c->items[2 * i + 1] || (c->items[2 * i] & 31)) { c->qd = c->kd = 0; break; }   /* thresholds: HVX only */
    }
    if (d[13] & 8) {                           /* format 4 ext block */
        const int32_t *e = d + 16 + 4 * c->nct + 2 * c->kt + ((d[13] & 2) ? 5 * c->nct : 0) + ((d[13] & 4) ? 7 * c->nct : 0);
        if (e[0] >= 1 && e[0] < c->MT) c->R = e[0];
        if (e[1] >= 0) {
            if (e[1] >= g_cnn_ntk) return AEE_EBADPARM;     /* own request not issued yet: plan error */
            c->wslot = g_cnn_tk[e[1]];
        }
        if (c->kd && e[2] > 0) { c->pfe = e + 2; c->pfk = 0; c->pfo = 0; }    /* UDMA pack: sliced between pack chunks */
        else {
            const int ie = cnn_issue(e + 2);       /* the next convs' weights: behind this conv's on the chain */
            if (ie) return ie;
        }
    }
    c->gen++;
    g_q8stat[6]++;
    atomic_store(&c->pnext, 0);
    atomic_store(&c->lnext, 0);
    atomic_store(&c->ldone, 0);
    atomic_store(&c->fnext, 0);
    atomic_store(&c->hdone, 0);
    uint64_t a = mbh_qt();
    c->tc = c->td = 0;
    mbh_parallel(cv_task, c, mbh_nworkers());
    ST(13, a);
    {
        const uint64_t e = mbh_qt();
        const int k = c->MT <= 2 ? 8 : 9;          /* 8 small, 9 big: (hmx end - start) | 10/11: lut tail | 12/15: fix + return */
        g_q8stat[k] += c->tb - a;
        if (c->tc) g_q8stat[k + 2] += c->tc - c->tb;
        g_q8stat[k == 8 ? 12 : 15] += e - (c->tc ? c->tc : c->tb);
    }
    a = mbh_qt();
    ST(14, a);
    return 0;
}

/* ---------------- S2D: padded plane -> 4 space-to-depth phase planes ----------------
 * d: src_p0 src_Wp src_rows H W src_pat {ph_p0 ph_Wp ph_rows} x 4 (order (0,0) (0,1) (1,0) (1,1)) */
typedef struct { const int32_t *d; int n, tot; } multi_t;
static void s2d_task(void *vc, int w, int nw)
{
    const multi_t *m = vc;
    int pl = 0, base_y = 0;
    for (int u = w; u < m->tot; u += nw) {
        while (u - base_y >= m->d[1 + 18 * pl + 2]) { base_y += m->d[1 + 18 * pl + 2]; pl++; }
        const int32_t *d = m->d + 1 + 18 * pl;
        const int Wp = d[1], pWp = d[7], Y = u - base_y;
        const int a = Y & 1, i = Y >> 1;
        const uint8_t *src = VT(d[0]) + (size_t)Y * Wp * 32;
        uint8_t *d0 = VT(d[6 + 3 * (2 * a)]) + (size_t)i * pWp * 32;
        uint8_t *d1 = VT(d[6 + 3 * (2 * a + 1)]) + (size_t)i * pWp * 32;
        const int nb = pWp * 32;
        for (int q = 0; q * 128 < nb; q++) {
            HVX_VectorPair P = Q6_W_vdeal_VVR(CU(src + 256 * q + 128), CU(src + 256 * q), -32);
            const int n = imin(128, nb - 128 * q);
            cnn_vstn(d0 + 128 * q, Q6_V_lo_W(P), n);
            cnn_vstn(d1 + 128 * q, Q6_V_hi_W(P), n);
        }
    }
}
static int cnn_s2d(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    multi_t m = {d, d[0], 0};
    for (int i = 0; i < m.n; i++) m.tot += d[1 + 18 * i + 2];
    mbh_parallel(s2d_task, &m, m.tot * 2 * d[1 + 7] < 12 * 128 ? 1 : mbh_nworkers());   /* tiny: no worker wake-up */
    return 0;
}

/* ---------------- ADD ----------------
 * d: A0a A0b A0o H W Wp coef S1 S2 pat */
typedef struct { const int32_t *d; int n, nv[16], tot; } add_t;
static void add_task(void *vc, int w, int nw)
{
    const add_t *t = vc;
    const int per = (t->tot + nw - 1) / nw, u0 = w * per, u1 = imin(t->tot, u0 + per);
    int pl = 0, base_v = 0;
    cnn_addc c;
    int cur = -1;
    for (int u = u0; u < u1; u++) {
        while (u - base_v >= t->nv[pl]) { base_v += t->nv[pl]; pl++; }
        const int32_t *d = t->d + 1 + 10 * pl;
        if (cur != pl) {
            const uint8_t *cf = VT(d[6]);
            c.mae = CV(cf); c.mao = CV(cf + 128); c.mbe = CV(cf + 256); c.mbo = CV(cf + 384);
            c.cee = CV(cf + 512); c.ceo = CV(cf + 640); c.coe = CV(cf + 768); c.coo = CV(cf + 896);
            c.s1 = d[7]; c.s2 = d[8];
            cur = pl;
        }
        const int v = u - base_v;
        CV(VT(d[2]) + 128 * v) = cnn_add(CV(VT(d[0]) + 128 * v), CV(VT(d[1]) + 128 * v), &c);
    }
}
static int cnn_add_op(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    add_t t;
    t.d = d; t.n = d[0]; t.tot = 0;
    if (t.n > 16) return AEE_EBADPARM;
    for (int i = 0; i < t.n; i++) { const int32_t *e = d + 1 + 10 * i; t.nv[i] = (e[3] * e[5] + 3) / 4; t.tot += t.nv[i]; }
    mbh_parallel(add_task, &t, mbh_nworkers());
    for (int i = 0; i < t.n; i++) {
        const int32_t *e = d + 1 + 10 * i;
        cnn_fixpads(VT(e[2]), CV(VT(e[9])), e[3], e[4], e[5], t.nv[i] * 4);
    }
    return 0;
}

/* ---------------- POOL (max, k x k, stride s, pad p; pads never win) ----------------
 * d: src_p0 H W Wp dst_A0 OH OW OWp k s p scr pat */
static void pool_one(const int32_t *d, int w)
{
    const int H = d[1], W = d[2], Wp = d[3], OH = d[5], OW = d[6], OWp = d[7], k = d[8], s = d[9], p = d[10];
    const uint8_t *src = VT(d[0]);
    uint8_t *dst = VT(d[4]), *scr = VT(d[11]) + (size_t)w * 65536;
    const int tw = (W + 2 * p + 16) * 32, hs = (OW * 32 + 127) & ~127, nvo = (OW + 3) / 4;
    uint8_t *T = scr, *Hb = scr + ((tw + 127) & ~127);
    const HVX_Vector zero = Q6_V_vzero();
    for (int i = 0; i < tw; i += 128) CV(T + i) = zero;
    for (int y = 0; y < H; y++) {
        cnn_copy(T + p * 32, src + ((size_t)(y + 1) * Wp + 1) * 32, W * 32);
        uint8_t *hr = Hb + (size_t)y * hs;
        if (s == 1) {
            for (int g = 0; g < nvo; g++) {
                HVX_Vector m = CU(T + 4 * g * 32);
                for (int j = 1; j < k; j++) m = Q6_Vub_vmax_VubVub(m, CU(T + (4 * g + j) * 32));
                CV(hr + 128 * g) = m;
            }
        } else {
            for (int g = 0; g < nvo; g++) {
                HVX_Vector m0 = CU(T + 8 * g * 32), m1 = CU(T + (8 * g + 4) * 32);
                for (int j = 1; j < k; j++) {
                    m0 = Q6_Vub_vmax_VubVub(m0, CU(T + (8 * g + j) * 32));
                    m1 = Q6_Vub_vmax_VubVub(m1, CU(T + (8 * g + 4 + j) * 32));
                }
                CV(hr + 128 * g) = Q6_V_lo_W(Q6_W_vdeal_VVR(m1, m0, -32));
            }
        }
    }
    for (int oy = 0; oy < OH; oy++) {
        const int r0 = imax(0, oy * s - p), r1 = imin(H, oy * s - p + k);
        uint8_t *orow = dst + (size_t)oy * OWp * 32;
        for (int g = 0; g < nvo; g++) {
            HVX_Vector m = CV(Hb + (size_t)r0 * hs + 128 * g);
            for (int r = r0 + 1; r < r1; r++) m = Q6_Vub_vmax_VubVub(m, CV(Hb + (size_t)r * hs + 128 * g));
            cnn_vstn(orow + 128 * g, m, imin(128, OW * 32 - 128 * g));
        }
    }
}
static void pool_task(void *vc, int w, int nw)
{
    const int32_t *d = vc;
    for (int i = w; i < d[0]; i += nw) pool_one(d + 1 + 13 * i, w);
}
static int cnn_pool(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    mbh_parallel(pool_task, (void *)d, imin(d[0], mbh_nworkers()));
    return 0;
}

/* ---------------- UP2 (nearest, x2) ----------------
 * d: src_A0 H W Wp dst_A0 dst_Wp pat OH OW */
static void up2_task(void *vc, int w, int nw)
{
    const int32_t *dd = vc;
    uint8_t *tmp = (uint8_t *)tscr(w);
    const int n = dd[0], H0 = dd[2];
    for (int u = w; u < n * H0; u += nw) {
        const int32_t *d = dd + 1 + 9 * (u / H0);
        const int y = u % H0, W = d[2], Wp = d[3], dWp = d[5];
        const uint8_t *s = VT(d[0]) + (size_t)y * Wp * 32;
        for (int g = 0; g * 4 < W; g++) {
            HVX_Vector v = CU(s + 128 * g);
            HVX_VectorPair P = Q6_W_vshuff_VVR(v, v, -32);
            CV(tmp + 256 * g) = Q6_V_lo_W(P);
            CV(tmp + 256 * g + 128) = Q6_V_hi_W(P);
        }
        uint8_t *o = VT(d[4]) + (size_t)(2 * y) * dWp * 32;
        cnn_copy(o, tmp, 2 * W * 32);
        cnn_copy(o + (size_t)dWp * 32, tmp, 2 * W * 32);
    }
}
static int cnn_up2(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    if (d[3] > 32) return AEE_EBADPARM;
    mbh_parallel(up2_task, (void *)d, mbh_nworkers());
    return 0;
}

/* ---------------- OUT: int16 planes (lo, hi) -> fp32 NCHW graph output ----------------
 * d: OH OW HW stage nitems {lo_A0 hi_A0 Wp cbase lane0 n scale_off} */
typedef struct { const int32_t *d; atomic_int next; } out_t;
static void out_task(void *vc, int w, int nw)
{
    out_t *t = vc;
    const int32_t *d = t->d;
    (void)nw; (void)w;
    const int OH = d[0], OW = d[1], ni = d[4];
    float *stage = (float *)VT(d[3]);
    const HVX_Vector zero = Q6_V_vzero();
    const int Wp0 = d[5 + 2], M = OH * Wp0, nch = (M + 31) / 32;     /* o-space pixels, 32-pixel chunks */
    (void)OW;
    for (;;) {
        const int u = atomic_fetch_add(&t->next, 1);
        if (u >= ni * nch) return;
        const int it = u / nch, ck = u - it * nch, p0 = 32 * ck, npx = imin(32, M - p0);
        const int32_t *e = d + 5 + 7 * it;
        const int cbase = e[3], lane0 = e[4], n = e[5];
        const float *sc = (const float *)(d + e[6]);
        const uint8_t *lo = VT(e[0]) + (size_t)p0 * 32, *hi = VT(e[1]) + (size_t)p0 * 32;
        if (lane0 == 0 && (n & 3) == 0) {          /* fast path: whole lane groups, transposes in registers */
            HVX_Vector l0 = CV(lo), l1 = CV(lo + 128), l2 = CV(lo + 256), l3 = CV(lo + 384);
            HVX_Vector l4 = CV(lo + 512), l5 = CV(lo + 640), l6 = CV(lo + 768), l7 = CV(lo + 896);
            HVX_Vector h0 = CV(hi), h1 = CV(hi + 128), h2 = CV(hi + 256), h3 = CV(hi + 384);
            HVX_Vector h4 = CV(hi + 512), h5 = CV(hi + 640), h6 = CV(hi + 768), h7 = CV(hi + 896);
            CNN_TR32B_R(l0, l1, l2, l3, l4, l5, l6, l7);
            CNN_TR32B_R(h0, h1, h2, h3, h4, h5, h6, h7);
            const int32_t *si = (const int32_t *)sc;
            float *d0 = stage + (size_t)cbase * M + p0;
            const int nb = npx * 4;
#define OUT_Q4(Lq, Hq, q) do { \
                HVX_VectorPair P_ = Q6_W_vshuff_VVR(Hq, Lq, -1); \
                HVX_VectorPair a0_ = Q6_Ww_vunpack_Vh(Q6_V_lo_W(P_)), a1_ = Q6_Ww_vunpack_Vh(Q6_V_hi_W(P_)); \
                float *dp_ = d0 + (size_t)(4 * (q)) * M; \
                HVX_Vector f0_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(a0_)), Q6_V_vsplat_R(si[4 * (q)])); \
                HVX_Vector f1_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(a0_)), Q6_V_vsplat_R(si[4 * (q) + 1])); \
                HVX_Vector f2_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(a1_)), Q6_V_vsplat_R(si[4 * (q) + 2])); \
                HVX_Vector f3_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(a1_)), Q6_V_vsplat_R(si[4 * (q) + 3])); \
                if (npx == 32) { CU(dp_) = f0_; CU(dp_ + M) = f1_; CU(dp_ + 2 * M) = f2_; CU(dp_ + 3 * M) = f3_; } \
                else { cnn_vstn((uint8_t *)dp_, f0_, nb); cnn_vstn((uint8_t *)(dp_ + M), f1_, nb); \
                       cnn_vstn((uint8_t *)(dp_ + 2 * M), f2_, nb); cnn_vstn((uint8_t *)(dp_ + 3 * M), f3_, nb); } } while (0)
            OUT_Q4(l0, h0, 0);
            if (n > 4) OUT_Q4(l1, h1, 1);
            if (n > 8) OUT_Q4(l2, h2, 2);
            if (n > 12) OUT_Q4(l3, h3, 3);
            if (n > 16) OUT_Q4(l4, h4, 4);
            if (n > 20) OUT_Q4(l5, h5, 5);
            if (n > 24) OUT_Q4(l6, h6, 6);
            if (n > 28) OUT_Q4(l7, h7, 7);
#undef OUT_Q4
            continue;
        }
        HVX_Vector L[8], Hh[8];
        for (int g = 0; g < 8; g++) {
            if (4 * g < npx) { L[g] = CV(lo + 128 * g); Hh[g] = CV(hi + 128 * g); }
            else L[g] = Hh[g] = zero;
        }
        cnn_tr32b(L);
        cnn_tr32b(Hh);
        for (int q = lane0 >> 2; q <= (lane0 + n - 1) >> 2; q++) {
            HVX_VectorPair P = Q6_W_vshuff_VVR(Hh[q], L[q], -1);       /* int16: lanes 4q, 4q+1 | 4q+2, 4q+3 (32 px each) */
            HVX_VectorPair a0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(P)), a1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(P));
            HVX_Vector wv[4] = {Q6_V_lo_W(a0), Q6_V_hi_W(a0), Q6_V_lo_W(a1), Q6_V_hi_W(a1)};
            for (int k = 0; k < 4; k++) {
                const int l = 4 * q + k;
                if (l < lane0 || l >= lane0 + n) continue;
                union { float f; int32_t i; } u_; u_.f = sc[l];
                HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(wv[k]), Q6_V_vsplat_R(u_.i));
                float *dp = stage + (size_t)(cbase + l - lane0) * M + p0;              /* stage [c][o-space] */
                if (npx == 32) CU(dp) = f; else cnn_vstn((uint8_t *)dp, f, npx * 4);
            }
        }
    }
}
static int cnn_out(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    if (d[1] > 32) return AEE_EBADPARM;
    out_t t;
    t.d = d;
    atomic_store(&t.next, 0);
    uint64_t a = mbh_qt();
    mbh_parallel(out_task, &t, mbh_nworkers());
    g_q8stat[7] += mbh_qt() - a;            /* st7: output op HVX span (ticks) */
    a = mbh_qt();
    int C = 0;
    for (int i = 0; i < d[4]; i++) C = imax(C, d[5 + 7 * i + 3] + d[5 + 7 * i + 5]);
    const int Wp0 = d[5 + 2];
    mbh_dma_2d(base + op->out0, VT(d[3]), (uint32_t)(d[1] * 4), (uint32_t)(C * d[0]), (uint32_t)(d[1] * 4), (uint32_t)(Wp0 * 4));
    if (d[5 + 7 * d[4]]) { mbh_dma_drain(); g_q8stat[14] += mbh_qt() - g_cnn_t0; }   /* last output op: all output DMA done */
    return 0;
}

/* ---------------- FILL (--live plans): VTCM regions <- 128-byte pattern vectors ----------------
 * d: n {off pat_off nbytes} x n  (the pads of a plane whose VTCM another plane used earlier in the run) */
static int cnn_fill_op(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    for (int i = 0; i < d[0]; i++) {
        const int32_t *e = d + 1 + 3 * i;
        if (e[2] > 0) cnn_fill(VT(e[0]), CV(VT(e[1])), e[2]);
    }
    return 0;
}

/* ---------------- OUTP: int16 planes (lo, hi) -> fp32 rows of a row-pitched graph output ----------------
 * d: OH OW Wp stage nitems pitch col last {lo_A0 hi_A0 cbase lane0 n scale_word} x nitems; the stage holds [c][OH OW]
 * (compact rows); one 2-D DMA puts channel c at out0 + (c pitch + col) floats (the export's head reshape + concat) */
typedef struct { const int32_t *d; int nx, nu; atomic_int next; } outp_t;
static void outp_task(void *vc, int w, int nw)
{
    outp_t *t = vc;
    const int32_t *d = t->d;
    (void)nw; (void)w;
    const int OH = d[0], OW = d[1], Wp = d[2], HW = OH * OW;
    float *stage = (float *)VT(d[3]);
    const HVX_Vector zero = Q6_V_vzero();
    for (;;) {
        const int u = atomic_fetch_add(&t->next, 1);
        if (u >= t->nu) return;
        const int it = u / (OH * t->nx), rem = u - it * OH * t->nx, y = rem / t->nx, x0 = 32 * (rem - y * t->nx);
        const int npx = imin(32, OW - x0);
        const int32_t *e = d + 8 + 6 * it;
        const int cbase = e[2], lane0 = e[3], n = e[4];
        const float *sc = (const float *)(d + e[5]);
        const uint8_t *lo = VT(e[0]) + ((size_t)y * Wp + x0) * 32, *hi = VT(e[1]) + ((size_t)y * Wp + x0) * 32;
        if (lane0 == 0 && (n & 3) == 0) {          /* fast path (as cnn_out): whole lane groups, transposes in registers */
            HVX_Vector l0 = CU(lo), l1 = CU(lo + 128), l2 = CU(lo + 256), l3 = CU(lo + 384);
            HVX_Vector l4 = CU(lo + 512), l5 = CU(lo + 640), l6 = CU(lo + 768), l7 = CU(lo + 896);
            HVX_Vector h0 = CU(hi), h1 = CU(hi + 128), h2 = CU(hi + 256), h3 = CU(hi + 384);
            HVX_Vector h4 = CU(hi + 512), h5 = CU(hi + 640), h6 = CU(hi + 768), h7 = CU(hi + 896);
            CNN_TR32B_R(l0, l1, l2, l3, l4, l5, l6, l7);
            CNN_TR32B_R(h0, h1, h2, h3, h4, h5, h6, h7);
            const int32_t *si = (const int32_t *)sc;
            float *d0 = stage + (size_t)cbase * HW + (size_t)y * OW + x0;
            const int nb = npx * 4;
#define OUTP_Q4(Lq, Hq, q) do { \
                HVX_VectorPair P_ = Q6_W_vshuff_VVR(Hq, Lq, -1); \
                HVX_VectorPair a0_ = Q6_Ww_vunpack_Vh(Q6_V_lo_W(P_)), a1_ = Q6_Ww_vunpack_Vh(Q6_V_hi_W(P_)); \
                float *dp_ = d0 + (size_t)(4 * (q)) * HW; \
                HVX_Vector f0_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(a0_)), Q6_V_vsplat_R(si[4 * (q)])); \
                HVX_Vector f1_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(a0_)), Q6_V_vsplat_R(si[4 * (q) + 1])); \
                HVX_Vector f2_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(a1_)), Q6_V_vsplat_R(si[4 * (q) + 2])); \
                HVX_Vector f3_ = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(a1_)), Q6_V_vsplat_R(si[4 * (q) + 3])); \
                if (npx == 32) { CU(dp_) = f0_; CU(dp_ + HW) = f1_; CU(dp_ + 2 * HW) = f2_; CU(dp_ + 3 * HW) = f3_; } \
                else { cnn_vstn((uint8_t *)dp_, f0_, nb); cnn_vstn((uint8_t *)(dp_ + HW), f1_, nb); \
                       cnn_vstn((uint8_t *)(dp_ + 2 * HW), f2_, nb); cnn_vstn((uint8_t *)(dp_ + 3 * HW), f3_, nb); } } while (0)
            OUTP_Q4(l0, h0, 0);
            if (n > 4) OUTP_Q4(l1, h1, 1);
            if (n > 8) OUTP_Q4(l2, h2, 2);
            if (n > 12) OUTP_Q4(l3, h3, 3);
            if (n > 16) OUTP_Q4(l4, h4, 4);
            if (n > 20) OUTP_Q4(l5, h5, 5);
            if (n > 24) OUTP_Q4(l6, h6, 6);
            if (n > 28) OUTP_Q4(l7, h7, 7);
#undef OUTP_Q4
            continue;
        }
        HVX_Vector L[8], Hh[8];
        for (int g = 0; g < 8; g++) {
            if (4 * g < npx) { L[g] = CU(lo + 128 * g); Hh[g] = CU(hi + 128 * g); }
            else L[g] = Hh[g] = zero;
        }
        cnn_tr32b(L);
        cnn_tr32b(Hh);
        for (int q = lane0 >> 2; q <= (lane0 + n - 1) >> 2; q++) {
            HVX_VectorPair P = Q6_W_vshuff_VVR(Hh[q], L[q], -1);
            HVX_VectorPair a0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(P)), a1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(P));
            HVX_Vector wv[4] = {Q6_V_lo_W(a0), Q6_V_hi_W(a0), Q6_V_lo_W(a1), Q6_V_hi_W(a1)};
            for (int k = 0; k < 4; k++) {
                const int l = 4 * q + k;
                if (l < lane0 || l >= lane0 + n) continue;
                union { float f; int32_t i; } u_; u_.f = sc[l];
                HVX_Vector f = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(wv[k]), Q6_V_vsplat_R(u_.i));
                float *dp = stage + (size_t)(cbase + l - lane0) * HW + (size_t)y * OW + x0;
                if (npx == 32) CU(dp) = f; else cnn_vstn((uint8_t *)dp, f, npx * 4);
            }
        }
    }
}
static int cnn_outp(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    outp_t t;
    t.d = d;
    t.nx = (d[1] + 31) / 32;
    t.nu = d[4] * d[0] * t.nx;
    atomic_store(&t.next, 0);
    uint64_t a = mbh_qt();
    mbh_parallel(outp_task, &t, imin(t.nu, mbh_nworkers()));
    g_q8stat[7] += mbh_qt() - a;
    int C = 0;
    for (int i = 0; i < d[4]; i++) C = imax(C, d[8 + 6 * i + 2] + d[8 + 6 * i + 4]);
    const uint32_t hw4 = (uint32_t)(d[0] * d[1] * 4);
    mbh_dma_2d(base + op->out0 + (size_t)d[6] * 4, VT(d[3]), hw4, (uint32_t)C, (uint32_t)d[5] * 4, hw4);
    if (d[7]) { mbh_dma_drain(); g_q8stat[14] += mbh_qt() - g_cnn_t0; }
    return 0;
}

/* ---------------- HEAD (DroNet): relu -> flatten -> gemm (N = 1 each) [-> sigmoid] ----------------
 * d: npl H W Wp {A0 zpat} x npl ng {woff zsum alpha beta sig} x ng ; weights [npl][H][W][32] s8 at desc + woff */
static int cnn_head(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    const int npl = d[0], H = d[1], W = d[2], Wp = d[3];
    const int ng = d[4 + 2 * npl];
    const int32_t *g = d + 5 + 2 * npl;
    if (W != 4) return AEE_EBADPARM;
    for (int k = 0; k < ng; k++, g += 5) {
        const int8_t *wt = (const int8_t *)((const uint8_t *)d + g[0]);
        HVX_Vector acc = Q6_V_vzero();
        for (int pl = 0; pl < npl; pl++) {
            const uint8_t *A0 = VT(d[4 + 2 * pl]);
            const HVX_Vector zp = CV(VT(d[5 + 2 * pl]));
            for (int y = 0; y < H; y++) {
                HVX_Vector v = Q6_Vub_vmax_VubVub(CU(A0 + (size_t)y * Wp * 32), zp);
                acc = Q6_Vw_vrmpyacc_VwVubVb(acc, v, CU(wt + ((size_t)pl * H + y) * 128));
            }
        }
        int32_t a[32] __attribute__((aligned(128)));
        CV(a) = acc;
        int32_t s = 0;
        for (int i = 0; i < 32; i++) s += a[i];
        s -= g[1];
        float al, be;
        memcpy(&al, &g[2], 4);
        memcpy(&be, &g[3], 4);
        float yv = (float)s * al;
        yv = yv + be;
        if (g[4]) yv = 1.0f / (1.0f + expf(-yv));
        float *o = (float *)(base + (k == 0 ? op->out0 : k == 1 ? op->out1 : op->out2));
        *o = yv;
        mbh_clean(o, 4);
    }
    return 0;
}


#define CNN_SERIAL_V 96                     /* vectors below which a 16-bit elementwise op runs on the executor alone */
/* ================= 16-bit activation kinds (W8A16 DroNet, subkinds 42..45) ================= */
/* THR16: q' = max(q, T) on 16-bit planes. d: n {src_lo src_hi dst_lo dst_hi H W Wp tvec pat_lo pat_hi} */
typedef struct { const int32_t *d, *fold; int n, nv[16], tot; } m16_t;
static void thr16_task(void *vc, int w, int nw)
{
    const m16_t *t = vc;
    const int per = (t->tot + nw - 1) / nw, u0 = w * per, u1 = imin(t->tot, u0 + per);
    int pl = 0, bv = 0;
    for (int u = u0; u < u1; u++) {
        while (u - bv >= t->nv[pl]) { bv += t->nv[pl]; pl++; }
        const int32_t *e = t->d + 1 + 10 * pl;
        const int v = u - bv;
        const HVX_Vector T = CV(VT(e[7]));
        HVX_Vector h0, h1, lo, hi;
        cnn_join16(CV(VT(e[0]) + 128 * v), CV(VT(e[1]) + 128 * v), &h0, &h1);
        cnn_split16(Q6_Vuh_vmax_VuhVuh(h0, T), Q6_Vuh_vmax_VuhVuh(h1, T), &lo, &hi);
        CV(VT(e[2]) + 128 * v) = lo;
        CV(VT(e[3]) + 128 * v) = hi;
    }
}
static int cnn_thr16(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    m16_t t; t.d = d; t.fold = NULL; t.n = d[0]; t.tot = 0;
    if (t.n > 16) return AEE_EBADPARM;
    for (int i = 0; i < t.n; i++) { const int32_t *e = d + 1 + 10 * i; t.nv[i] = (e[4] * e[6] + 3) / 4; t.tot += t.nv[i]; }
    mbh_parallel(thr16_task, &t, t.tot < CNN_SERIAL_V ? 1 : mbh_nworkers());
    for (int i = 0; i < t.n; i++) {
        const int32_t *e = d + 1 + 10 * i;
        cnn_fixpads(VT(e[2]), CV(VT(e[8])), e[4], e[5], e[6], t.nv[i] * 4);
        cnn_fixpads(VT(e[3]), CV(VT(e[9])), e[4], e[5], e[6], t.nv[i] * 4);
    }
    return 0;
}

/* S2D (+ THR16) folded into a 16-bit producer (format 3). f: pWp tvec {raw lo 00 01 10 11} {raw hi ..} {thr lo ..}
 * {thr hi ..} (0 = absent). Pixels k0..k1-1 of the 4-pixel vectors (lo, hi) are pixels (y, x0 + k - k0) of the plane. */
static inline void scat16(const int32_t *f, int y, int x0, int k0, int k1, HVX_Vector lo, HVX_Vector hi)
{
    HVX_Vector tl = lo, th = hi;
    if (f[1]) {
        HVX_Vector h0, h1;
        const HVX_Vector T = CV(VT(f[1]));
        cnn_join16(lo, hi, &h0, &h1);
        cnn_split16(Q6_Vuh_vmax_VuhVuh(h0, T), Q6_Vuh_vmax_VuhVuh(h1, T), &tl, &th);
    }
    const int Y = y + 1, pWp = f[0];
    if (k0 == 0 && k1 == 4) {                     /* 4 pixels on one row: pixels 0, 2 and 1, 3 are 2 adjacent pixels of 2 phases */
        const int X = x0 + 1, ia = 2 * (Y & 1) + (X & 1), ib = 2 * (Y & 1) + ((X + 1) & 1);
        const uint32_t oa = (uint32_t)((Y >> 1) * pWp + (X >> 1)) * 32, ob = (uint32_t)((Y >> 1) * pWp + ((X + 1) >> 1)) * 32;
#define SC2(base, v) do { HVX_VectorPair P_ = Q6_W_vdeal_VVR(v, v, -32); \
            if (f[base + ia]) cnn_vstn(VT(f[base + ia] + oa), Q6_V_lo_W(P_), 64); \
            if (f[base + ib]) cnn_vstn(VT(f[base + ib] + ob), Q6_V_hi_W(P_), 64); } while (0)
        SC2(2, lo); SC2(6, hi); SC2(10, tl); SC2(14, th);
#undef SC2
        return;
    }
    for (int k = k0; k < k1; k++) {
        const int X = x0 + k - k0 + 1, idx = 2 * (Y & 1) + (X & 1);
        const uint32_t off = (uint32_t)((Y >> 1) * pWp + (X >> 1)) * 32;
        const int r = 32 * k;
        if (f[2 + idx]) cnn_vstn(VT(f[2 + idx] + off), Q6_V_vror_VR(lo, r), 32);
        if (f[6 + idx]) cnn_vstn(VT(f[6 + idx] + off), Q6_V_vror_VR(hi, r), 32);
        if (f[10 + idx]) cnn_vstn(VT(f[10 + idx] + off), Q6_V_vror_VR(tl, r), 32);
        if (f[14 + idx]) cnn_vstn(VT(f[14 + idx] + off), Q6_V_vror_VR(th, r), 32);
    }
}
/* o-space vector v (pixels 4v..4v+3) of a plane of width W, pitch Wp, height H -> its valid row segments */
static inline void scat16o(const int32_t *f, int v, int H, int W, int Wp, HVX_Vector lo, HVX_Vector hi)
{
    int o = 4 * v, k = 0;
    while (k < 4) {
        const int y = o / Wp, x = o - y * Wp;
        if (y >= H) return;
        int n = imin(4 - k, Wp - x);                   /* pixels of this vector on row y */
        const int nv = imin(n, W - x);                 /* valid ones (x < W) */
        if (nv > 0) scat16(f, y, x, k, k + nv, lo, hi);
        k += n; o += n;
    }
}
/* ADD16. d: n {a_lo a_hi b_lo b_hi o_lo o_hi H W Wp coef S pat_lo pat_hi}; coef = ma | mb | ce | co (128 B each) */
static void add16_task(void *vc, int w, int nw)
{
    const m16_t *t = vc;
    const int per = (t->tot + nw - 1) / nw, u0 = w * per, u1 = imin(t->tot, u0 + per);
    int pl = 0, bv = 0, cur = -1;
    cnn_add16c c;
    for (int u = u0; u < u1; u++) {
        while (u - bv >= t->nv[pl]) { bv += t->nv[pl]; pl++; }
        const int32_t *e = t->d + 1 + 13 * pl;
        if (cur != pl) {
            const uint8_t *cf = VT(e[9]);
            c.ma = CV(cf); c.mb = CV(cf + 128); c.ce = CV(cf + 256); c.co = CV(cf + 384); c.s = e[10];
            cur = pl;
        }
        const int v = u - bv;
        HVX_Vector a0, a1, b0, b1, lo, hi;
        cnn_join16(CV(VT(e[0]) + 128 * v), CV(VT(e[1]) + 128 * v), &a0, &a1);
        cnn_join16(CV(VT(e[2]) + 128 * v), CV(VT(e[3]) + 128 * v), &b0, &b1);
        cnn_split16(cnn_add16h(a0, b0, &c), cnn_add16h(a1, b1, &c), &lo, &hi);
        CV(VT(e[4]) + 128 * v) = lo;
        CV(VT(e[5]) + 128 * v) = hi;
        if (t->fold) {
            const int32_t *f = t->fold + 18 * pl;
            if (f[0]) scat16o(f, v, e[6], e[7], e[8], lo, hi);
        }
    }
}
static int cnn_add16(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    m16_t t; t.d = d; t.fold = NULL; t.n = d[0]; t.tot = 0;
    if (t.n > 16) return AEE_EBADPARM;
    for (int i = 0; i < t.n; i++) { const int32_t *e = d + 1 + 13 * i; t.nv[i] = (e[6] * e[8] + 3) / 4; t.tot += t.nv[i]; }
    t.fold = d[1 + 13 * t.n] ? d + 2 + 13 * t.n : NULL;
    mbh_parallel(add16_task, &t, t.tot < CNN_SERIAL_V ? 1 : mbh_nworkers());
    for (int i = 0; i < t.n; i++) {
        const int32_t *e = d + 1 + 13 * i;
        cnn_fixpads(VT(e[4]), CV(VT(e[11])), e[6], e[7], e[8], t.nv[i] * 4);
        cnn_fixpads(VT(e[5]), CV(VT(e[12])), e[6], e[7], e[8], t.nv[i] * 4);
    }
    return 0;
}

/* POOL16 (max, pads never win). d: n {src_p0_lo src_p0_hi H W Wp dst_A0_lo dst_A0_hi OH OW OWp k s p scr}
 * units = (plane pair, output row): each output row max-reduces its k input rows (horizontal pass per row, uint16
 * pixels of 64 bytes in a per-thread scratch row) */
typedef struct { const int32_t *d, *fold; int tot; } pool16_t;
static void pool16_task(void *vc, int w, int nw)
{
    const pool16_t *pt = vc;
    const int32_t *dd = pt->d;
    const HVX_Vector zero = Q6_V_vzero();
    for (int u = w; u < pt->tot; u += nw) {
        int pl = 0, oy = u;
        while (oy >= dd[1 + 14 * pl + 7]) { oy -= dd[1 + 14 * pl + 7]; pl++; }
        const int32_t *d = dd + 1 + 14 * pl;
        const int H = d[2], W = d[3], Wp = d[4], OW = d[8], OWp = d[9], k = d[10], s = d[11], p = d[12];
        const int nvo = (OW + 3) / 4, tw = (W + 2 * p + 16) * 64;
        uint8_t *T = VT(d[13]) + (size_t)w * 131072;
        HVX_Vector acc[16];
        if (nvo > 8) return;
        for (int g = 0; g < 2 * nvo; g++) acc[g] = zero;
        for (int i = 0; i < tw; i += 128) CV(T + i) = zero;
        const int r0 = imax(0, oy * s - p), r1 = imin(H, oy * s - p + k);
        for (int y = r0; y < r1; y++) {
            const uint8_t *rl = VT(d[0]) + ((size_t)(y + 1) * Wp + 1) * 32, *rh = VT(d[1]) + ((size_t)(y + 1) * Wp + 1) * 32;
            for (int g = 0; 4 * g < W; g++) {
                HVX_Vector h0, h1;
                cnn_join16(CU(rl + 128 * g), CU(rh + 128 * g), &h0, &h1);
                const int np = imin(4, W - 4 * g);
                cnn_vstn(T + (size_t)(p + 4 * g) * 64, h0, imin(2, np) * 64);
                if (np > 2) cnn_vstn(T + (size_t)(p + 4 * g + 2) * 64, h1, (np - 2) * 64);
            }
            for (int g = 0; g < 2 * nvo; g++) {
                if (s == 1) {
                    HVX_Vector m = CU(T + (size_t)(2 * g) * 64);
                    for (int j = 1; j < k; j++) m = Q6_Vuh_vmax_VuhVuh(m, CU(T + (size_t)(2 * g + j) * 64));
                    acc[g] = Q6_Vuh_vmax_VuhVuh(acc[g], m);
                } else {
                    const int x0 = 4 * g;
                    HVX_Vector a = CU(T + (size_t)x0 * 64), bb = CU(T + (size_t)(x0 + 2) * 64);
                    for (int j = 1; j < k; j++) {
                        a = Q6_Vuh_vmax_VuhVuh(a, CU(T + (size_t)(x0 + j) * 64));
                        bb = Q6_Vuh_vmax_VuhVuh(bb, CU(T + (size_t)(x0 + 2 + j) * 64));
                    }
                    acc[g] = Q6_Vuh_vmax_VuhVuh(acc[g], Q6_V_lo_W(Q6_W_vdeal_VVR(bb, a, -64)));
                }
            }
        }
        uint8_t *ol = VT(d[5]) + (size_t)oy * OWp * 32, *oh = VT(d[6]) + (size_t)oy * OWp * 32;
        for (int g = 0; g < nvo; g++) {
            HVX_Vector lo, hi;
            cnn_split16(acc[2 * g], acc[2 * g + 1], &lo, &hi);
            const int nb = imin(128, OW * 32 - 128 * g);
            cnn_vstn(ol + 128 * g, lo, nb);
            cnn_vstn(oh + 128 * g, hi, nb);
            if (pt->fold && pt->fold[18 * pl]) scat16(pt->fold + 18 * pl, oy, 4 * g, 0, imin(4, OW - 4 * g), lo, hi);
        }
    }
}
static int cnn_pool16(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    pool16_t pt = {d, NULL, 0};
    for (int i = 0; i < d[0]; i++) pt.tot += d[1 + 14 * i + 7];
    pt.fold = d[1 + 14 * d[0]] ? d + 2 + 14 * d[0] : NULL;
    mbh_parallel(pool16_task, &pt, mbh_nworkers());
    return 0;
}

/* HEAD16: relu'd (THR16) 16-bit planes -> NCHW gemm (N = 1 each) [-> sigmoid].
 * d: npl H W Wp {A0_lo A0_hi} x npl ng {woff zsum_lo zsum_hi alpha beta sig} x ng ; weights [npl][H][W][32] s8 */
static int cnn_head16(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    const int npl = d[0], H = d[1], W = d[2], Wp = d[3];
    const int ng = d[4 + 3 * npl];             /* format 3: {A0_lo A0_hi tvec} per plane; tvec: threshold (THR16 folded) */
    const int32_t *g = d + 5 + 3 * npl;
    if (W != 4) return AEE_EBADPARM;
    for (int k = 0; k < ng; k++, g += 6) {
        const int8_t *wt = (const int8_t *)((const uint8_t *)d + g[0]);
        HVX_Vector al = Q6_V_vzero(), ah = Q6_V_vzero();
        for (int pl = 0; pl < npl; pl++) {
            const uint8_t *L = VT(d[4 + 3 * pl]), *Hh = VT(d[5 + 3 * pl]);
            const int tv = d[6 + 3 * pl];
            for (int y = 0; y < H; y++) {
                const HVX_Vector wv = CU(wt + ((size_t)pl * H + y) * 128);
                HVX_Vector lv = CU(L + (size_t)y * Wp * 32), hv = CU(Hh + (size_t)y * Wp * 32);
                if (tv) {
                    HVX_Vector h0, h1;
                    const HVX_Vector T = CV(VT(tv));
                    cnn_join16(lv, hv, &h0, &h1);
                    cnn_split16(Q6_Vuh_vmax_VuhVuh(h0, T), Q6_Vuh_vmax_VuhVuh(h1, T), &lv, &hv);
                }
                al = Q6_Vw_vrmpyacc_VwVubVb(al, lv, wv);
                ah = Q6_Vw_vrmpyacc_VwVubVb(ah, hv, wv);
            }
        }
        int32_t a[64] __attribute__((aligned(128)));
        CV(a) = al; CV(a + 32) = ah;
        int64_t sl = 0, sh = 0;
        for (int i = 0; i < 32; i++) { sl += a[i]; sh += a[32 + i]; }
        const int64_t zs = (int64_t)(((uint64_t)(uint32_t)g[2] << 32) | (uint32_t)g[1]);
        const int64_t acc = sl + 256 * sh - zs;
        float alf, be;
        memcpy(&alf, &g[3], 4);
        memcpy(&be, &g[4], 4);
        float yv = (float)acc * alf;
        yv = yv + be;
        if (g[5]) yv = 1.0f / (1.0f + expf(-yv));
        float *o = (float *)(base + (k == 0 ? op->out0 : k == 1 ? op->out1 : op->out2));
        *o = yv;
        mbh_clean(o, 4);
    }
    return 0;
}

/* ---------------- BENCH (debug, subkind 41): HVX kernel rates on VTCM scratch; ticks into g_q8stat[8..15] ---------------- */
typedef struct { int which, n; } bench_t;
static void bench_task(void *vc, int w, int nw)
{
    const bench_t *b = vc;
    (void)nw;
    uint8_t *src = VT(g_cnn_tscr) + (size_t)w * CNN_TSCR, *dst = VT(0x200000) + (size_t)w * 65536;
    uint8_t *s2 = VT(0x100000) + (size_t)w * 65536;
    const HVX_Vector t0 = CV(src), t1 = CV(src + 128);
    int which = b->which;
    if (which >= 10) which = w == 0 ? 5 : which - 10;      /* 10..14: executor HMX (5) while workers run kernel which-10 */
    uint64_t ta = mbh_qt();
    for (int it = 0; it < b->n; it++) {
        switch (which) {
        case 0: for (int k = 0; k < 16; k++) CV(dst + 128 * k) = CV(s2 + 128 * k); break;          /* aligned copy */
        case 1: cv_pack_tile(dst, s2 + 32, NULL, 0); break;                                        /* pack, off 32 */
        case 2: cv_pack_tile(dst, s2, NULL, 0); break;                                            /* pack aligned */
        case 3: for (int k = 0; k < 16; k++) CV(dst + 128 * k) = cnn_lut(CV(dst + 128 * k), t0, t1); break;
        case 4: for (int k = 0; k < 16; k++) CV(dst + 128 * k) = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(CV(s2 + 128 * k))); break;
        default: {                      /* HMX (executor only): 5 = kt 8 one deep + cvt, 6 = 8 deep of 1 + cvt,
                                           7 = 5 + syncht, 8 = kt 32 one deep + cvt, 9 = kt 1 + cvt */
            uint8_t *A = VT(0x300000), *W = VT(0x380000), *B = VT(0x3C0000), *O = VT(0x3D0000);
            const int kt = b->which == 8 ? 32 : b->which == 9 ? 1 : 8;
            __asm__ volatile("mxclracc\n" ::: "memory");
            if (b->which == 6) {
                for (int q = 0; q < 8; q++)
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                     ::"r"(A + q * 2048), "r"(2047u), "r"(W + q * 1024), "r"(mbh_wt_range(1024u)) : "memory");
            } else {
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(A), "r"(2048u * kt - 1), "r"(W), "r"(mbh_wt_range(1024u * kt)) : "memory");
            }
            mbh_bias_bank(B);
            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(O + (it & 7) * 2048), "r"(0x3Fu << 5) : "memory");
            if (b->which == 7) __asm__ volatile("syncht\n" ::: "memory");
            if (it == b->n - 1) __asm__ volatile("syncht\n" ::: "memory");
        }
        }
    }
    if (b->which >= 10) STA(w == 0 ? 12 : 13, ta);
}
static int cnn_bench(const mbh_op *op)
{
    bench_t b = {op->ip[1], op->ip[2]};
    uint64_t a = mbh_qt();
    mbh_parallel(bench_task, &b, op->ip[3]);
    g_q8stat[8 + (op->ip[4] & 7)] += mbh_qt() - a;
    return 0;
}

int mbh_cnn(const mbh_op *op, uint8_t *base)
{
    switch (op->ip[0]) {
    case 41: return cnn_bench(op);
    case 42: return cnn_add16(op, base);
    case 43: return cnn_thr16(op, base);
    case 44: return cnn_pool16(op, base);
    case 45: return cnn_head16(op, base);
    case SUB_LOAD: return cnn_load(op, base);
    case SUB_IN: return cnn_in(op, base);
    case SUB_CONV: return cnn_conv(op, base);
    case SUB_S2D: return cnn_s2d(op, base);
    case SUB_ADD: return cnn_add_op(op, base);
    case SUB_POOL: return cnn_pool(op, base);
    case SUB_UP2: return cnn_up2(op, base);
    case SUB_OUT: return cnn_out(op, base);
    case SUB_HEAD: return cnn_head(op, base);
    case SUB_FILL: return cnn_fill_op(op, base);
    case SUB_OUTP: return cnn_outp(op, base);
    case SUB_WPF: return cnn_wpf(op, base);
    case SUB_SPILL: return cnn_spill(op, base);
    case SUB_RESTORE: return cnn_restore(op, base);
    }
    return AEE_EUNSUPPORTED;
}
