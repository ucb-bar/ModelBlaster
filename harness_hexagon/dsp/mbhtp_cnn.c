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
#define VT(off) (g_vtcm + (uint32_t)(off))
#define CT_SAT 0x8000u
#define CT_WRAPK 0x8003u
#define CT_WRAP 0x8002u

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }

/* ---------------- LOAD (and debug dump) ---------------- */
static int32_t g_cnn_id;
static uint32_t g_cnn_tscr;
static uint64_t g_cnn_t0;                /* LOAD time stamp: counter 14 = LOAD start -> end of the last output op */              /* per-thread VTCM scratch: g_cnn_tscr + w * CNN_TSCR (set by LOAD, ip[3]) */
#define CNN_TSCR 32768u
static inline HVX_Vector *tscr(int w) { return (HVX_Vector *)VT(g_cnn_tscr + (uint32_t)w * CNN_TSCR); }
static unsigned g_cnn_rctx;
static uint8_t *g_cnn_vt;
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
    g_cnn_tscr = (uint32_t)op->ip[3];
    g_cnn_t0 = mbh_qt();
    /* L2 prefetch of the following ops' table entries and descriptors (DDR; a cold miss per op costs ~0.3 us) */
    for (int k = 1; k <= op->ip[4]; k++) {
        const mbh_op *o = op + k;
        Q6_l2fetch_AR((void *)o, (128u << 16) | (128u << 8) | 2u);
        Q6_l2fetch_AR(base + o->w, (128u << 16) | (128u << 8) | 8u);
    }
    if (g_cnn_id != op->ip[1] || g_cnn_rctx != g_rctx || g_cnn_vt != g_vtcm) {
        if ((uint32_t)op->ip[2] > g_vtcm_size) return AEE_ENOMEMORY;
        mbh_dma_1d(g_vtcm, base + op->w, (uint32_t)op->ip[2]);
        mbh_dma_drain();
        g_cnn_id = op->ip[1];
        g_cnn_rctx = g_rctx;
        g_cnn_vt = g_vtcm;
        g_cnn_stat[0]++;
    }
    return 0;
}

/* ---------------- IN: fp32 NCHW input -> quantized padded channels -> stem im2col plane ----------------
 * d: S OH OW Wp A0 stage qbuf qpitch mt */
typedef struct { const int32_t *d; int c; int sl[3]; atomic_int ready; } in_t;
static void in_quant_task(void *vc, int w, int nw)
{
    const in_t *t = vc;
    const int32_t *d = t->d;
    const int S = d[0], qp = d[7];
    in_t *tm = (in_t *)vc;
    if (w == 0) {
        /* zero pad rows 0 and S + 1 of each channel (the region doubles as the output-0 stage) */
        for (int c = 0; c < 3; c++)
            for (int rr = 0; rr < 2; rr++) {
                uint8_t *z = VT(d[6]) + ((size_t)c * (S + 2) + (rr ? S + 1 : 0)) * qp;
                for (int i = 0; i < qp; i += 128) CV(z + i) = Q6_V_vzero();
            }
        for (int c = 0; c < 3; c++) { mbh_dma_wait(tm->sl[c]); atomic_store_explicit(&tm->ready, c + 1, memory_order_release); }
    }
    const HVX_Vector k255 = Q6_V_vsplat_R(0x437f0000), khalf = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector zero = Q6_V_vzero(), lo = Q6_V_vzero(), hi = Q6_V_vsplat_R(255);
    const int nv = (S + 2 + 127) / 128;
    for (int rr = w; rr < 3 * S; rr += nw) {
        const int c = rr / S, r = rr - c * S;
        while (atomic_load_explicit(&tm->ready, memory_order_acquire) <= c) __asm__ volatile("pause(#4)");
        const float *row = (const float *)VT(d[5]) + ((size_t)c * S + r) * S;
        uint8_t *qr = VT(d[6]) + ((size_t)c * (S + 2) + r + 1) * qp;
        HVX_Vector prev = zero;
        for (int k = 0; k < nv; k++) {
            HVX_Vector wv[4];
            for (int j = 0; j < 4; j++) {
                const int x0 = 128 * k + 32 * j;
                if (x0 >= S) { wv[j] = zero; continue; }
                HVX_Vector f = CU(row + x0);
                f = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, k255), khalf);
                HVX_Vector q = Q6_Vw_equals_Vsf(f);
                q = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, lo), hi);
                if (S - x0 < 32) q = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4 * (S - x0)), q, zero);
                wv[j] = q;
            }
            HVX_Vector h0 = Q6_Vh_vpacke_VwVw(wv[1], wv[0]), h1 = Q6_Vh_vpacke_VwVw(wv[3], wv[2]);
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
    for (int oy = w; oy < OH; oy += nw) {
        cnt++;
        for (int k = 27; k < 32; k++) x[k] = zero;
        for (int c = 0; c < 3; c++)
            for (int kh = 0; kh < 3; kh++) {
                const uint8_t *qr = Q + ((size_t)c * (S + 2) + 2 * oy + kh) * qp;
                HVX_VectorPair P = Q6_W_vdeal_VVR(CV(qr + 128), CV(qr), -1);
                HVX_Vector E = Q6_V_lo_W(P), O = Q6_V_hi_W(P);
                x[(kh * 3 + 0) * 3 + c] = E;
                x[(kh * 3 + 1) * 3 + c] = O;
                x[(kh * 3 + 2) * 3 + c] = Q6_V_valign_VVR(zero, E, 1);
            }
        cnn_tr32x128_2p(x, tb);
        const HVX_Vector *y = x;
        uint8_t *dst = A0 + (size_t)oy * Wp * 32;
        const int nb = Wp * 32;
        int g = 0;
        for (; (g + 1) * 128 <= nb; g++) CU(dst + 128 * g) = y[g];
        if (g * 128 < nb) cnn_vstn(dst + 128 * g, y[g], nb - g * 128);
    }
    (void)t0; (void)cnt;
}
static int cnn_in(const mbh_op *op, uint8_t *base)
{
    const int32_t *d = (const int32_t *)(base + op->w);
    const int S = d[0];
    in_t t;
    t.d = d; t.c = 0;
    atomic_store(&t.ready, 0);
    int *sl = t.sl;
    for (int c = 0; c < 3; c++)
        sl[c] = mbh_dma_1d(VT(d[5]) + (size_t)c * S * S * 4, base + op->in0 + (size_t)c * S * S * 4, (uint32_t)(S * S * 4));
    uint64_t a = mbh_qt();
    mbh_parallel(in_quant_task, &t, mbh_nworkers());
    a = mbh_qt();
    mbh_parallel(in_i2c_task, &t, mbh_nworkers());

    return 0;
}

/* ---------------- CONV ---------------- */
#define CV_CH 8                           /* k-tiles per pack unit */
#define CV_MAXU 4096
typedef struct {
    const int32_t *d, *outs, *items;
    int MT, kt, nct, mode, Wp, H, W, nb, npu, nunits, ch, fine, nofix;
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
static inline __attribute__((always_inline)) void cv_pack_tile(uint8_t *restrict dst, const uint8_t *restrict src, const uint8_t *thr)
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
#pragma unroll
    for (int k = 0; k < 16; k += 2) cnn_rows2act2(v[k], v[k + 1], &d[k], &d[k + 1]);
}
static void cv_pack_unit(cv_t *c, int u)
{
    const int r = u / c->npu, j = u - r * c->npu;
    const int i0 = j * c->ch, i1 = imin(i0 + c->ch, c->kt);
    for (int i = i0; i < i1; i++) {
        const int thr = c->items[2 * i + 1];
        cv_pack_tile(c->pk + ((size_t)r * c->kt + i) * 2048, VT(c->items[2 * i]) + (size_t)r * 2048, thr ? VT(thr) : NULL);
    }
    atomic_store_explicit(&g_cvflag[u], c->gen, memory_order_release);
}
static int cv_try_pack(cv_t *c)
{
    const int u = atomic_fetch_add(&c->pnext, 1);
    if (u >= c->nunits) return 0;
    uint64_t a = mbh_qt();
    cv_pack_unit(c, u);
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
/* after HMX of row tile r: restore the pixel row order (cnn_unperm8) of every output tile, with the LUT for silu */
static void cv_lut_one(cv_t *c, int t)
{
    const int nu = c->MT * c->nct, np = c->mode == 2 ? 2 : 1;
    const int r = t / c->nct, j = t - r * c->nct;
    uint64_t a = mbh_qt();
    for (int q = 0; q < np; q++) {
        HVX_Vector *p = (HVX_Vector *)(VT(c->outs[3 * j + q]) + (size_t)r * 2048);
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
/* restore / LUT units in tile order, each after its HMX tile is done (workers pack first, then come here) */
static void cv_lut_units(cv_t *c)
{
    const int nu = c->MT * c->nct;
    for (;;) {
        const int t = atomic_fetch_add(&c->lnext, 1);
        if (t >= nu) return;
        while (atomic_load_explicit(&c->hdone, memory_order_acquire) <= t) __asm__ volatile("pause(#4)");
        cv_lut_one(c, t);
    }
}
/* pad fix units, once every output tile has been restored: (plane j, block of 8 image rows) + one tail unit per plane */
#define FX_R 8
static void cv_fix_units(cv_t *c)
{
    if (c->mode == 2 || c->nofix) return;
    const int nb = (c->H + FX_R - 1) / FX_R + 1, nu = nb * c->nct;
    for (;;) {
        const int u = atomic_fetch_add(&c->fnext, 1);
        if (u >= nu) return;
        while (atomic_load_explicit(&c->ldone, memory_order_acquire) < c->MT * c->nct) __asm__ volatile("pause(#4)");
        const int j = u / nb, b = u - j * nb;
        uint8_t *A0 = VT(c->outs[3 * j]);
        const HVX_Vector pat = CV(VT(c->outs[3 * j + 2]));
        if (b == nb - 1) {
            const int t0 = c->H * c->Wp, n = c->MT * 64 - t0;
            if (n > 0) cnn_fill(A0 + (size_t)t0 * 32, pat, n * 32);
        } else {
            const int y1 = imin(c->H, (b + 1) * FX_R);
            for (int y = b * FX_R; y < y1; y++) cnn_vstn(A0 + ((size_t)y * c->Wp + c->W) * 32, pat, 64);
        }
        c->td = mbh_qt();
    }
}
static void cv_hmx(cv_t *c)
{
    const uint32_t orng = 0x3Fu << 5;
    const int kt = c->kt;
    for (int r = 0; r < c->MT; r++) {
        for (int j = 0; j < c->nct; j++) {
            const uint8_t *w0 = c->wt + (size_t)j * kt * 1024;
            __asm__ volatile("mxclracc\n" ::: "memory");
            for (int q = 0; q < c->npu; q++) {
                const int u = r * c->npu + q;
                if (j == 0) {
                    uint64_t a = mbh_qt();
                    while (atomic_load_explicit(&g_cvflag[u], memory_order_acquire) != c->gen)
                        if (!cv_try_pack(c)) __asm__ volatile("pause(#4)");
                    STA(0, a);
                }
                const int i0 = q * c->ch, n = imin(c->ch, kt - i0);
                const uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * 1024u);
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(c->pk + ((size_t)r * kt + i0) * 2048), "r"(ar), "r"(w0 + (size_t)i0 * 1024), "r"(wr)
                                 : "memory");
            }
            const uint8_t *bk = c->bk + (size_t)j * c->nb * 256;
            if (c->mode == 2) {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[3 * j]) + (size_t)r * 2048), "r"(orng) : "memory");
                mbh_bias_bank(bk + 256);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[3 * j + 1]) + (size_t)r * 2048), "r"(orng) : "memory");
            } else {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(VT(c->outs[3 * j]) + (size_t)r * 2048), "r"(orng) : "memory");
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
    if (w == 0) { uint64_t a = mbh_qt(); cv_hmx(c); STA(2, a); c->tb = mbh_qt(); }
    else while (cv_try_pack(c)) { }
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
    c->items = d + 16 + 3 * c->nct;
    c->ch = imax(1, imin(CV_CH, (c->MT * c->kt + 11) / 12));
    c->npu = (c->kt + c->ch - 1) / c->ch;
    c->fine = c->MT * c->nct <= 16;
    c->nofix = d[13];                          /* no consumer reads the pads of these planes */
    c->nunits = c->MT * c->npu;
    if (c->nunits > CV_MAXU) return AEE_EBADPARM;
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
        if (k == 8) g_q8stat[7] += 1;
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
    mbh_parallel(s2d_task, &m, mbh_nworkers());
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
    a = mbh_qt();
    int C = 0;
    for (int i = 0; i < d[4]; i++) C = imax(C, d[5 + 7 * i + 3] + d[5 + 7 * i + 5]);
    const int Wp0 = d[5 + 2];
    mbh_dma_2d(base + op->out0, VT(d[3]), (uint32_t)(d[1] * 4), (uint32_t)(C * d[0]), (uint32_t)(d[1] * 4), (uint32_t)(Wp0 * 4));
    if (d[5 + 7 * d[4]]) { mbh_dma_drain(); g_q8stat[14] += mbh_qt() - g_cnn_t0; }   /* last output op: all output DMA done */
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
        case 1: cv_pack_tile(dst, s2 + 32, NULL); break;                                         /* pack, off 32 */
        case 2: cv_pack_tile(dst, s2, NULL); break;                                              /* pack aligned */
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
    case SUB_LOAD: return cnn_load(op, base);
    case SUB_IN: return cnn_in(op, base);
    case SUB_CONV: return cnn_conv(op, base);
    case SUB_S2D: return cnn_s2d(op, base);
    case SUB_ADD: return cnn_add_op(op, base);
    case SUB_POOL: return cnn_pool(op, base);
    case SUB_UP2: return cnn_up2(op, base);
    case SUB_OUT: return cnn_out(op, base);
    case SUB_HEAD: return cnn_head(op, base);
    }
    return AEE_EUNSUPPORTED;
}
