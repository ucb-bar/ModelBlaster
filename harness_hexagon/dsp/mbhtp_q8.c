/* Static W8A8 kinds (opt-in plan variant, REPORT 16f): uint8 NHWC activations with per-tensor static scales, int8
 * per-output-channel weights, requantization inside the HMX output convert. Not the K3 numerics: these kinds only
 * appear in plans built by harness_hexagon/q8/q8_plan.py, so default plans never reach this file. The arithmetic is
 * defined by q8_model.py; src/htp_q8.c holds the byte-exact CPU reference that --check compares against.
 *
 * Layouts: activations are padded NHWC uint8 [H + 2p][W + 2p][C] in the arena (zero borders written by nobody),
 * int16 NHWC for the downsample branch, two uint8 planes (lo, hi) for the 16-bit decoder tensors.
 * HMX int8 (REPORT 12.3): activation tile 64 x 32 at (m/4)*128 + k*4 + m%4, weight tile 32 x 32 at (k/4)*128 + n*4 +
 * k%4, output byte tile 64 x 32 row-major; convert = (acc + ib) >> (24 - E), control 0x8000 saturating (u8),
 * 0x8002 wrap (low byte), bit 0 keeps the accumulator for a second convert (probe 30: exact for mantissa 0). */
#pragma clang fp contract(off)
#include <stdlib.h>
#include <stddef.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_q8.h"

#define TILE 2048u
#define WT8 1024u
#define BANK 256u
#define KV 5
#define CT_SAT 0x8000u
#define CT_WRAPK 0x8003u
#define CT_WRAP 0x8002u

static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline HVX_Vector vldu(const void *p) { return *(const HVX_UVector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }
static inline void vstu(void *p, HVX_Vector v) { *(HVX_UVector *)p = v; }
static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
int g_q8_noph;                          /* debug: 1 = direct packing for every conv (probe 30 n = 4: set) */
static inline int getenv_q8_noph(void) { return g_q8_noph; }
/* opt-in scheduling options (host env HTP_Q8X, op flags bits 4..: same arithmetic, byte-identical outputs) */
static uint32_t g_q8x;
#define Q8X_DEEP 1u                     /* tile-major phase layout: one :deep HMX instruction per kh tap */
#define Q8X_DIO 0x10u                   /* arena tensors: residual skip read and output rows written in place */
#define Q8X_WPF 0x20u                   /* arena plans: a conv prefetches the next conv's weights + banks into VTCM */
static const mbh_op *g_pfop;            /* conv whose weights the previous conv prefetched (at g_pfofs) */
static uint32_t g_pfofs;
static int g_pfw[16], g_pfbk;
#define g_q8deep (g_q8x & Q8X_DEEP)
/* vipl3 options (host env HTP_Q8V -> op fp[7] bits; same arithmetic, byte-identical outputs) */
static uint32_t g_q8v;
#define Q8V_EPI 1u                      /* RT mode-2 epilogue: branch-free, software-pipelined row-tile loop (N = 64) */
#define Q8V_OUTF 2u                     /* generic conv residual epilogue fused with the int16 tile reassembly */
#define Q8V_RTX0 1024u                  /* RT mode-0 convs: pad-column masking on the executor (no worker launch per block) */
/* bits 11-14: RT conv rows per block / 4 (0 = 8); bits 15-18: RT stem rows per block / 4 (0 = 8) */
#define Q8V_INDIR 512u                  /* input quantize writes the VTCM output rows in place (no per-row DMA) */
#define Q8V_AL2 256u                    /* aligned loads / stores in the input quantize and the fused residual epilogue */
#define Q8V_POOLF 128u                  /* RT stem fused maxpool: hoisted row pointers, straight tile loop */
#define Q8V_STAL 64u                    /* stem32 pack: the 4 shifted windows of a unit from 2 / 5 loads + valign */
#define Q8V_ALGN 32u                    /* encoder im2col / phase packs: aligned loads when every address is 128-aligned */
#define Q8V_DCAL 8u                     /* dconv im2col: aligned loads when every address is 128-aligned */
#define Q8V_DCLS 4u                     /* dconv goal epilogue: border classes from a per-row table (no division per row) */
/* vipl4 options (round 3): bits 19.. */
#define Q8V_RAMP (1u << 19)             /* generic convs: small first / last row blocks (shorter fill / drain), same HMX tiles */
#define Q8V_RAMPRT (1u << 20)           /* RT convs: small first / last row blocks */
#define Q8V_DSF (1u << 21)
#define Q8V_FRT (1u << 24)              /* host + DSP: flat RT planes (row pitch P = 64 m + 32 px, tiles across rows), layer 2 on RT; mbh_op M bit 5: fused ds output as HMX tiles in place, bit 6: mode-3 skip is such tiles */
#define Q8V_FNX (1u << 26)              /* flat RT convs: next flat conv's weights + block-0 phase buffer issued by the previous one */
#define Q8V_EAL (1u << 28)              /* RT mode-2 epilogue (rt_epi2): aligned skip loads when the skip rows are 128-aligned */
#define Q8V_S2F (1u << 27)              /* host + DSP: layer-1 output as parity flat planes, the layer-2 stride-2 conv as UDMA taps + one :deep (M bits 7, 8, 9) */
#define Q8V_STD (1u << 25)              /* RT stem (C = 4): packed tiles column-tile-major, the 7 kh tiles of an output tile in one :deep */
#define Q8V_RTNX (1u << 23)             /* RT convs: the next RT conv's first phase buffer is DMA'd during this conv's last HMX step */
#define Q8V_ST2 (1u << 22)              /* host + DSP, RT stem with C = 1: two k-tiles of (kw, 4 kh) instead of 7 of (kw) */              /* host: downsample 1x1 s2 conv fused into the preceding 3x3 s2 conv (centre tap) */

/* row-block schedule of a conv: uniform blocks of R rows, or (ramp) a small first and last block with the middle
 * blocks at most R rows, chosen so that the HMX row-tile count does not grow (tiles(rb) = rb * tpr for row-aligned
 * layouts, ceil(rb * OW / 64) for raster tiles). Cached per op (table slot, op pointer, R). Returns the block count. */
static struct { const void *op; int R, n; uint16_t bo[64], br[64]; } g_blk[64];
static int q8_tiles_of(int rb, int OW, int tpr) { return tpr ? rb * tpr : (rb * OW + 63) >> 6; }
static int q8_blocks(const void *op, int ramp, int OH, int OW, int tpr, int R, const uint16_t **bo, const uint16_t **br)
{
    typeof(&g_blk[0]) c = &g_blk[((uintptr_t)op / sizeof(mbh_op)) & 63];
    const int key = R | ramp << 16;
    if (c->op == op && c->R == key) { *bo = c->bo; *br = c->br; return c->n; }
    int n = 0;
    const int nu = (OH + R - 1) / R;
    int Tu = 0;
    for (int b = 0; b < nu; b++) Tu += q8_tiles_of(OH - b * R < R ? OH - b * R : R, OW, tpr);
    int b0 = 0, bl = 0, bm = 0, bk = 0, bc = 1 << 30;
    if (ramp && OH >= 3 && nu <= 40) {
        const int lim = R / 2 > 1 ? R / 2 : 1;
        for (int r0 = 1; r0 <= lim; r0++)
            for (int rl = 1; rl <= lim && r0 + rl < OH; rl++) {
                const int m = OH - r0 - rl, k = (m + R - 1) / R;
                if (k + 2 > 62 || k + 2 > nu + 3) continue;
                /* middle: k blocks as even as possible */
                int T = q8_tiles_of(r0, OW, tpr) + q8_tiles_of(rl, OW, tpr);
                for (int i = 0; i < k; i++) T += q8_tiles_of(m / k + (i < m % k), OW, tpr);
                if (T > Tu) continue;
                const int cost = (r0 + rl) * 4 + k;      /* fill + drain rows first, then step count */
                if (cost < bc) { bc = cost; b0 = r0; bl = rl; bm = m; bk = k; }
            }
    }
    if (bc < (1 << 30) && b0 + bl < 2 * R) {
        int y = 0;
        c->bo[n] = 0; c->br[n++] = (uint16_t)b0; y = b0;
        for (int i = 0; i < bk; i++) { const int s = bm / bk + (i < bm % bk); c->bo[n] = (uint16_t)y; c->br[n++] = (uint16_t)s; y += s; }
        c->bo[n] = (uint16_t)y; c->br[n++] = (uint16_t)bl;
    } else
        for (int b = 0; b < nu && b < 64; b++) { c->bo[n] = (uint16_t)(b * R); c->br[n++] = (uint16_t)(OH - b * R < R ? OH - b * R : R); }
    c->op = op; c->R = key; c->n = n;
    *bo = c->bo; *br = c->br;
    return n;
}
/* VTCM activation arena (host plan, src/htp_q8.c): op->nt = arena bytes at the top of VTCM, n0 / n1 / n2 = offset + 1
 * reserved, n0 / n1 / n2 = arena hi of in0 / in1 / out0 (0: the DDR arena) */
static uint8_t *g_q8top;                /* top of VTCM; a tensor with arena hi v sits at g_q8top - v */
static inline uint8_t *q8a(uint8_t *base, uint32_t off, int32_t v) { return v ? g_q8top - v : base + off; }
/* zero the pad border of an arena-resident padded NHWC tensor [H + 2p][W + 2p][pitch] (DDR tensors keep the zero
 * borders of the arena allocation; an arena region is reused, so its producer clears the border) */
static inline void zfill(uint8_t *d, size_t n)    /* exact zero fill with HVX stores (scalar VTCM stores are slow) */
{
    const HVX_Vector z = Q6_V_vzero();
    size_t o = 0;
    for (; o + 128 <= n; o += 128) vstu(d + o, z);
    if (o < n) memset(d + o, 0, n - o);
}
static void q8_zero_border(uint8_t *Y, int H, int W, int p, int pitch)
{
    if (!p) return;
    const size_t rb = (size_t)(W + 2 * p) * pitch, pb = (size_t)p * pitch;
    const HVX_Vector z = Q6_V_vzero();
    if (g_q8x & 8) {                    /* debug: scalar zeroing */
        memset(Y, 0, (size_t)p * rb);
        memset(Y + (size_t)(H + p) * rb, 0, (size_t)p * rb);
        for (int y = p; y < H + p; y++) { memset(Y + (size_t)y * rb, 0, pb); memset(Y + (size_t)y * rb + rb - pb, 0, pb); }
        return;
    }
    zfill(Y, (size_t)p * rb);
    /* side borders: whole-vector stores may run into the interior / the next row's left border, which are written
     * later (interior) or zeroed here as well (borders); the bottom rows are filled exactly last */
    for (int y = p; y < H + p; y++) {
        uint8_t *r = Y + (size_t)y * rb;
        for (size_t o = 0; o < pb; o += 128) vstu(r + o, z);
        for (size_t o = 0; o < pb; o += 128) vstu(r + rb - pb + o, z);
    }
    zfill(Y + (size_t)(H + p) * rb, (size_t)p * rb);
}
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);
uint64_t g_q8stat[16];                  /* qtimer ticks: 0 dma-in wait, 1 pack, 2 hmx, 3 assemble+epilogue, 4 dma-out wait,
                                           5 weights wait, 6 calls */
/* per-op stage ticks (HTP_Q8STAT=2): slot = op table index % 64; 0 total, 1 prologue, 2 loop dma waits, 3 hmx (no
 * weight waits), 4 weight-slot waits, 5 join waits, 6 tail (assemble + drain), 7 calls */
uint64_t g_q8op[64][16];          /* [8] = op->w (host matches it to the op); 9 pack, 10 out, 11 pool unit ticks (sum over workers) */
static uint64_t *g_q8cur;

/* ---- probe 30: one 64 x 32 x (32 kt) int8 HMX tile product and up to two output converts ----
 * src = A tile (2048, u8, activation layout) | W tile (1024, s8, weight layout) | bank0 (256) | bank1 (256) |
 *       ctrl0, ctrl1, nconv, kt (u32 each); the same A / W tile is accumulated kt times.
 * dst = nconv x 2048 output byte tiles (row-major 64 x 32). */
/* ---- probe 31: UDMA read bandwidth DDR -> VTCM with 1 or 2 issuing threads (own descriptor chain per thread) ---- */
typedef struct { const uint8_t *src; uint8_t *dst; uint32_t bytes, chunk; uint64_t t; } bw_job;
static void bw_chain(bw_job *j)
{
    static mbh_dma2d ring[2][64] __attribute__((aligned(64)));
    static mbh_dma2d dummy[2] __attribute__((aligned(64)));
    const int me = j->chunk >> 31;
    const uint32_t ch = j->chunk & 0x7fffffffu;
    mbh_dma2d *tail = &dummy[me];
    memset(tail, 0, sizeof *tail);
    tail->done = 1;
    unsigned push = 0, waited = 0;
    uint64_t t0 = mbh_qt();
    for (uint32_t o = 0; o < j->bytes; o += ch) {
        if (push - waited >= 64) {
            while (!((volatile mbh_dma2d *)&ring[me][waited % 64])->done) { unsigned r; __asm__ volatile(" %0 = dmpoll" : "=r"(r) : : "memory"); }
            waited++;
        }
        mbh_dma2d *x = &ring[me][push++ % 64];
        memset(x, 0, sizeof *x);
        x->desc_size = 1; x->desc_type = 9; x->src_bypass = 1; x->dst_bypass = 1;
        x->src = (uint32_t)(uintptr_t)(j->src + o);
        x->dst = (uint32_t)(uintptr_t)(j->dst + (o % (1u << 20)));
        x->row_size = ch; x->nrows_lo = 1; x->src_stride = ch; x->dst_stride = ch;
        __asm__ volatile(" release(%0):at" ::"r"(x));
        __asm__ volatile(" dmlink(%0, %1)" ::"r"(tail), "r"(x));
        tail = x;
    }
    while (!((volatile mbh_dma2d *)tail)->done) { unsigned r; __asm__ volatile(" %0 = dmpoll" : "=r"(r) : : "memory"); }
    j->t = mbh_qt() - t0;
}
static void bw_task(void *vc, int w, int nw) { (void)nw; bw_job *j = vc; if (w < 2) bw_chain(&j[w]); }

int mbh_q8_test(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns)
{
    if (which == 31) {                   /* src = {threads, MB per thread, chunk KB}; st[1..2] = ticks per thread */
        int32_t a[3];
        if (n < 12 || ns < 3) return AEE_EBADPARM;
        memcpy(a, src, 12);
        const uint32_t bytes = (uint32_t)a[1] << 20;
        uint8_t *buf = malloc((size_t)bytes * 2 + 4096);
        if (!buf) return AEE_ENOMEMORY;
        bw_job j[2] = {{buf, g_vtcm, bytes, (uint32_t)a[2] << 10, 0}, {buf + bytes, g_vtcm + (2u << 20), bytes, ((uint32_t)a[2] << 10) | 0x80000000u, 0}};
        if (a[0] == 3) {                           /* VTCM -> VTCM: 16 x 1 MB from +4 MB to +0, one chain */
            uint64_t tt = 0;
            for (int r = 0; r < 16; r++) {
                bw_job jj = {g_vtcm + (4u << 20), g_vtcm, 1u << 20, (uint32_t)a[2] << 10, 0};
                bw_chain(&jj);
                tt += jj.t;
            }
            j[0].t = tt;
        } else if (a[0] == 4) {                    /* VTCM -> VTCM, 2D: 2048-byte rows, 16 rows per descriptor, dst stride 3 x 2048 */
            uint64_t t0 = mbh_qt();
            int l = -1;
            for (uint32_t o = 0; o < bytes; o += 16u * 2048) {
                const uint32_t so = o % (1u << 20);
                l = mbh_dma_2d(g_vtcm + (so / 2048 % 16 == 0 ? 0 : 0) + ((so * 3) % (3u << 20)) / 3 / 2048 * 2048, g_vtcm + (4u << 20) + so, 2048, 16, 3 * 2048, 2048);
            }
            mbh_dma_wait(l);
            j[0].t = mbh_qt() - t0;
        } else if (a[0] == 1) bw_chain(&j[0]);
        else mbh_parallel(bw_task, j, 2);
        st[1] = (int64_t)j[0].t; st[2] = (int64_t)j[1].t;
        free(buf);
        (void)dst; (void)m;
        return 0;
    }
    if (which != 30) return AEE_EBADPARM;
    if (n == 0 && m >= 128 && ns >= 1) {          /* counters (read and reset) */
        memcpy(dst, g_q8stat, sizeof g_q8stat);
        memset(g_q8stat, 0, sizeof g_q8stat);
        return 0;
    }
    if (n == 32 && ns >= 2) {                     /* probe 30c: timing. src = mode, ar, nw, reps, nact (activation tiles cycled) */
        uint32_t md, ar, nw, reps, na;
        memcpy(&md, src, 4); memcpy(&ar, src + 4, 4); memcpy(&nw, src + 8, 4); memcpy(&reps, src + 12, 4); memcpy(&na, src + 16, 4);
        if (nw < 1 || nw > 32 || na < 1 || na > 64) return AEE_EBADPARM;
        uint8_t *V = g_vtcm, *A = V, *W = V + 262144;
        const uint32_t wr = mbh_wt_range(nw * WT8);
        __asm__ volatile("mxclracc\n" ::: "memory");
        uint64_t t0 = mbh_qt();
        for (uint32_t i = 0; i < reps; i++) {
            const uint8_t *a = A + (i % na) * 4096;
            if (md == 0) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a), "r"(ar), "r"(W), "r"(wr) : "memory");
            else if (md == 1) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a), "r"(ar), "r"(W), "r"(wr) : "memory");
            else if (md == 2) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a), "r"(ar), "r"(W), "r"(wr) : "memory");
            else __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a), "r"(ar), "r"(W), "r"(wr) : "memory");
        }
        __asm__ volatile("syncht\n" ::: "memory");
        st[1] = (int64_t)(mbh_qt() - t0);
        (void)dst;
        return 0;
    }
    if (n == 8192 + 20 && m >= 2048) {            /* probe 30d (vq-yolo-htp): 30b at an activation offset aoff (bytes from a
                                                     64 KB-aligned VTCM base): can HMX read a cnn plane k-tile in place? */
        uint32_t ar, nw, ws, md, ao;
        memcpy(&ar, src + 8192, 4); memcpy(&nw, src + 8196, 4); memcpy(&ws, src + 8200, 4); memcpy(&md, src + 8204, 4);
        memcpy(&ao, src + 8208, 4);
        if (nw < 1 || nw > 16 || ws >= nw || ar > 8191 || ao > 8192) return AEE_EBADPARM;
        uint8_t *A = g_vtcm + 131072 + ao, *W = g_vtcm + 16384, *B = g_vtcm + 65536, *O = g_vtcm + 69632;
        memset(g_vtcm + 131072, 0, 32768);
        memcpy(A, src, 8192);
        memset(W, 0, nw * WT8);
        for (int k = 0; k < 32; k++) W[ws * WT8 + (k / 4) * 128 + k * 4 + k % 4] = 1;
        uint32_t *bk = (uint32_t *)B;
        for (int j = 0; j < 32; j++) { bk[j] = 24u << 10; bk[32 + j] = 0; }
        memset(O, 0, 2048);
        const uint32_t wr = mbh_wt_range(nw * WT8), orng = 0x3Fu << 5;
        __asm__ volatile("mxclracc\n" ::: "memory");
        if (md == 0) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        else if (md == 1) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        else if (md == 2) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        else __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        mbh_bias_bank(B);
        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(O), "r"(orng) : "memory");
        __asm__ volatile("syncht\n" ::: "memory");
        memcpy(dst, O, 2048);
        return 0;
    }
    if (n == 8192 + 16 && m >= 2048) {            /* probe 30b: activation modes. src = 8 KB activation | ar, nw, wsel, mode */
        uint32_t ar, nw, ws, md;
        memcpy(&ar, src + 8192, 4); memcpy(&nw, src + 8196, 4); memcpy(&ws, src + 8200, 4); memcpy(&md, src + 8204, 4);
        if (nw < 1 || nw > 16 || ws >= nw || ar > 8191) return AEE_EBADPARM;
        uint8_t *V = g_vtcm, *A = V, *W = V + 16384, *B = V + 65536, *O = V + 69632;
        memcpy(A, src, 8192);
        memset(W, 0, nw * WT8);
        for (int k = 0; k < 32; k++) W[ws * WT8 + (k / 4) * 128 + k * 4 + k % 4] = 1;
        uint32_t *bk = (uint32_t *)B;
        for (int j = 0; j < 32; j++) { bk[j] = 24u << 10; bk[32 + j] = 0; }
        memset(O, 0, 2048);
        const uint32_t wr = mbh_wt_range(nw * WT8), orng = 0x3Fu << 5;
        __asm__ volatile("mxclracc\n" ::: "memory");
        if (md == 0) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        else if (md == 1) __asm__ volatile("{\n activation.ub = mxmem(%0, %1):above\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        else __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
        mbh_bias_bank(B);
        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(O), "r"(orng) : "memory");
        __asm__ volatile("syncht\n" ::: "memory");
        memcpy(dst, O, 2048);
        return 0;
    }
    if (n == 1 && m >= (int)sizeof g_q8op) {      /* per-op table (read and reset) */
        memcpy(dst, g_q8op, sizeof g_q8op);
        memset(g_q8op, 0, sizeof g_q8op);
        return 0;
    }
    if (n < 2048 + 1024 + 512 + 16) return AEE_EBADPARM;
    uint32_t ctrl0, ctrl1, nconv, kt;
    memcpy(&ctrl0, src + 3584, 4);
    memcpy(&ctrl1, src + 3588, 4);
    memcpy(&nconv, src + 3592, 4);
    memcpy(&kt, src + 3596, 4);
    if (nconv < 1 || nconv > 2 || kt < 1 || kt > 32 || (uint32_t)m < nconv * TILE) return AEE_EBADPARM;
    uint8_t *V = g_vtcm;
    uint8_t *A = V, *W = V + 65536, *B = V + 98304, *O = V + 102400;
    for (uint32_t i = 0; i < kt; i++) { memcpy(A + i * TILE, src, TILE); memcpy(W + i * WT8, src + 2048, WT8); }
    memcpy(B, src + 3072, 512);
    const uint32_t orng = 0x3Fu << 5, ar = 2048u * kt - 1, wr = mbh_wt_range(kt * WT8);
    __asm__ volatile("mxclracc\n" ::: "memory");
    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                     ::"r"(A), "r"(ar), "r"(W), "r"(wr) : "memory");
    for (uint32_t q = 0; q < nconv; q++) {
        mbh_bias_bank(B + q * BANK);
        const uint32_t c = q ? ctrl1 : ctrl0;
        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(c) : "memory");
        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(O + q * TILE), "r"(orng) : "memory");
    }
    __asm__ volatile("syncht\n" ::: "memory");
    memcpy(dst, O, nconv * TILE);
    return 0;
}

/* ======================= shared pieces ======================= */

/* 4-row byte interleave into the activation tile layout: r0..r3 = 128 k-bytes of rows m..m+3 -> 4 tile vectors
 * (k 0..31, 32..63, 64..95, 96..127 of the 4 rows) */
static inline __attribute__((always_inline)) void il4(HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3, HVX_Vector *o)
{
    HVX_VectorPair a = Q6_W_vshuff_VVR(r1, r0, -1), b = Q6_W_vshuff_VVR(r3, r2, -1);
    HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2);
    HVX_VectorPair hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
    o[0] = Q6_V_lo_W(lo); o[1] = Q6_V_hi_W(lo); o[2] = Q6_V_lo_W(hi); o[3] = Q6_V_hi_W(hi);
}

/* HMX: out tiles [r][c][np] for row tiles [0, nrt) x column tiles [c0, c1); A tiles [r][kt], W tiles [c][kt] (W points
 * at column tile c0), banks [c][nbank][256] (banks point at c0). np = 1 (saturating u8), 2 (int16 planes lo / hi),
 * 4 (exact int32 byte planes) */
static const int *g_wslot;              /* per-column-tile weight DMA slots of the first HMX pass of an op (or NULL) */
static void hmx_run(const uint8_t *A, const uint8_t *W, const uint8_t *banks, int nbank, uint8_t *C, int nrt, int nct_all,
                    int c0, int c1, int kt, int np)
{
    const uint32_t orng = 0x3Fu << 5; UT_HOPEN();
    for (int c = c0; c < c1; c++) {
        if (g_wslot) { uint64_t tw = g_q8cur ? mbh_qt() : 0; mbh_dma_wait(g_wslot[c]); if (g_q8cur) g_q8cur[4] += mbh_qt() - tw; }
        const uint8_t *b0 = W + (size_t)(c - c0) * kt * WT8, *bk = banks + (size_t)(c - c0) * nbank * BANK;
        for (int r = 0; r < nrt; r++) {
            const uint8_t *a0 = A + (size_t)r * kt * TILE;
            uint8_t *o = C + ((size_t)r * nct_all + c) * np * TILE;
            __asm__ volatile("mxclracc\n" ::: "memory");
            for (int k = 0; k < kt; k += 32) {
                const int n = kt - k < 32 ? kt - k : 32;
                const uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * WT8);
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(a0 + (size_t)k * TILE), "r"(ar), "r"(b0 + (size_t)k * WT8), "r"(wr) : "memory");
            }
            if (np == 1) {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
            } else {
                for (int q = 0; q < np; q++) {
                    mbh_bias_bank(bk + q * BANK);
                    const uint32_t ct = q == np - 1 ? CT_WRAP : CT_WRAPK;
                    __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(ct) : "memory");
                    __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + q * TILE), "r"(orng) : "memory");
                }
            }
        }
    }
    MBH_SYNCHT();
}

/* tile space -> NHWC rows. u8: tiles [r][c] (64 x 32 bytes) -> rows of nct*32 bytes (stride rs, 128-aligned when
 * nct >= 4, rs = 64 when nct = 2). g = 4-row group (rows 4g..4g+3 of row tile g / 16). */
static inline void asm_u8t(const uint8_t *T, int nct, int np, int pl, int rt, int gi, uint8_t *dst, int rs);
static inline void asm_u8(const uint8_t *T, int nct, int np, int pl, int g, uint8_t *dst, int rs)
{
    asm_u8t(T, nct, np, pl, g >> 4, g & 15, dst, rs);
}
static inline void asm_u8t(const uint8_t *T, int nct, int np, int pl, int rt, int gi, uint8_t *dst, int rs)
{
    const uint8_t *t0 = T + ((size_t)rt * nct * np + pl) * TILE + gi * 128;
#define TV(c) vld(t0 + (size_t)(c) * np * TILE)
    if (nct == 1) { vstu(dst, TV(0)); vstu(dst + rs, Q6_V_vror_VR(TV(0), 32)); vstu(dst + 2 * rs, Q6_V_vror_VR(TV(0), 64)); vstu(dst + 3 * rs, Q6_V_vror_VR(TV(0), 96)); return; }
    if (nct == 2) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(TV(1), TV(0), -32);
        vst(dst, Q6_V_lo_W(p)); vst(dst + 2 * rs, Q6_V_hi_W(p));
        return;
    }
    for (int q = 0; q < nct / 4; q++) {
        HVX_VectorPair a = Q6_W_vshuff_VVR(TV(4 * q + 1), TV(4 * q), -32), b = Q6_W_vshuff_VVR(TV(4 * q + 3), TV(4 * q + 2), -32);
        HVX_VectorPair x = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -64), y = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -64);
        vst(dst + q * 128, Q6_V_lo_W(x)); vst(dst + rs + q * 128, Q6_V_hi_W(x));
        vst(dst + 2 * rs + q * 128, Q6_V_lo_W(y)); vst(dst + 3 * rs + q * 128, Q6_V_hi_W(y));
    }
#undef TV
}

/* int16 tiles (planes lo, hi) -> NHWC int16 rows of nct*64 bytes (stride rs, multiple of 128) */
static inline void asm_i16(const uint8_t *T, int nct, int rt, int gi, uint8_t *dst, int rs)
{
    const uint8_t *t0 = T + (size_t)rt * nct * 2 * TILE + gi * 128;
    for (int p = 0; p < nct / 2; p++) {
        const uint8_t *ta = t0 + (size_t)(2 * p) * 2 * TILE, *tb = ta + 2 * TILE;
        HVX_VectorPair ua = Q6_W_vshuff_VVR(vld(ta + TILE), vld(ta), -1);       /* rows m,m+1 | m+2,m+3 (int16) */
        HVX_VectorPair ub = Q6_W_vshuff_VVR(vld(tb + TILE), vld(tb), -1);
        HVX_VectorPair x = Q6_W_vshuff_VVR(Q6_V_lo_W(ub), Q6_V_lo_W(ua), -64);
        HVX_VectorPair y = Q6_W_vshuff_VVR(Q6_V_hi_W(ub), Q6_V_hi_W(ua), -64);
        vst(dst + p * 128, Q6_V_lo_W(x)); vst(dst + rs + p * 128, Q6_V_hi_W(x));
        vst(dst + 2 * rs + p * 128, Q6_V_lo_W(y)); vst(dst + 3 * rs + p * 128, Q6_V_hi_W(y));
    }
}

/* ======================= Q8_CONV: implicit-GEMM conv, HMX convert requantization ======================= */
/* Blocks of R output image rows (MB = R * OW rows, OW % 4 == 0 so a 4-row group never leaves an image row). Software
 * pipeline per block b: the executor runs HMX on block b while the HVX workers pack block b + 1 and assemble block
 * b - 1; input slabs are DMA'd two blocks ahead (3 buffers), output rows leave by UDMA from double-buffered staging. */
typedef struct {
    const uint8_t *slab;                /* VTCM: padded input rows of the block, slab row 0 = padded row y0 */
    int y0;
    uint8_t *tiles;                     /* [nrt][kt][2048] */
    uint8_t *stage;                     /* generic pack: [4 * nworkers][Kp + 128] */
    int oy0, Rb, rows;
} cv_blk;

typedef struct {
    const mbh_op *op;
    cv_blk pk;                          /* block to pack (valid when npk > 0) */
    const uint8_t *otiles;              /* block to assemble */
    uint8_t *ost, *ost8;
    const uint8_t *sk;
    /* direct I/O (option Q8X_DIO, arena tensors): skip read in place (skd = the skip tensor), output rows written in
     * place (yd = the output tensor); ooy0 = first output row of the block being assembled */
    const uint8_t *skd;
    uint8_t *yd;
    int ooy0;
    uint8_t *rtY;                       /* generic conv writing RT planes (op M bit 16): plane stride, row stride, phi */
    uint32_t rtPS, rtRS;
    int rtphi;
    int orows;
    int npk, nout, upr;                 /* pack units (row, 8-group chunk), out units (4-row groups), units per row */
    int fast;
    int ph, PL, Wgp;                    /* phase layout (stride-1 3x3): plane length in vectors, groups per row */
    int st32;                           /* stem32 layout */
    int oupr, tpr;                      /* out units per block row; tiles per output row (phase layout, else 0) */
    int npool;                          /* fused maxpool: pooled rows of block b - 2 */
    const uint8_t *dso;                 /* fused downsample (Q8V_DSF): its int16 tiles of the block being assembled */
    uint8_t *dsY;                       /* its output (arena, int16 NHWC [OH][OW][N], unpadded) */
    const uint8_t *pcur, *pprev;        /* stem rows of that block / last stem row of the block before (NULL: zero) */
    uint8_t *pdst, *vmx;                /* pooled rows staging; per-worker vertical-max rows */
    /* Q8V_XPK: nxp units pack the next conv xop's block-0 rows xr0 .. (xupr units per row) into xpk.tiles; each waits
     * for its input rows of this conv (rdone[y] == oupr: every out unit of row y done); out units count into rdone */
    const mbh_op *xop;
    cv_blk xpk;
    int nxp, xr0, xupr;
    atomic_int *rdone;
    atomic_int next;
} cv_ctx;

/* phase layout of a block (stride 1, 3x3, pad 1): plane (kw, cb) holds, for each slab row yy and output group g
 * (4 consecutive output pixels), the 128-byte activation-tile slice of input pixels 4g + kw .. 4g + kw + 3, channels
 * 32 cb .. 32 cb + 31: B[((kw * CB + cb) * PL + yy * Wgp + g) * 128], Wgp = the output row's groups rounded up to 16
 * (HMX activation tiles must be 2048-aligned: probed, a 128-aligned tile address computes garbage). An HMX row tile
 * (16 groups of one output row) of tap (kh, kw, cb) is then 16 consecutive vectors at (yy = r + kh, 16 j): no per-tap
 * packing. C = 64: one interleave gives two phases (pixel x and x + 1 share the 128-byte loads). */
static inline __attribute__((always_inline)) void phase_unit(const mbh_op *op, const cv_blk *b, int yy, int g0, int g1, int PL, int Wgp)
{
    const int IW = op->ip[3], C = op->ip[4], CB = C >> 5, rowb = (IW + 2) * C;
    const uint8_t *row = b->slab + (size_t)yy * rowb;
    uint8_t *B = b->tiles;
    /* g_q8deep: tile-major phase layout, the 3 CB planes of one (slab row, 16-group tile) are consecutive 2048-byte
     * tiles, so HMX reads one kh tap with one :deep instruction */
    const int NP = 3 * CB, tpr = Wgp >> 4;
    const size_t pl = g_q8deep ? TILE : (size_t)PL * 128;
    if (C == 64 && g_q8deep && !((uintptr_t)row & 127)) {
        /* aligned loads: a group is 256 bytes (4 pixels), pixel-shifted rows come from valign of aligned neighbours
         * (the next group's first vector is carried) */
        const uint8_t *__restrict px = row + (size_t)(4 * g0) * C;
        HVX_Vector v0 = vld(px);
        for (int g = g0; g < g1; g++, px += 256) {
            const HVX_Vector v1 = vld(px + 128), v2 = vld(px + 256), v3 = vld(px + 384);
            const HVX_Vector a = Q6_V_valign_VVR(v1, v0, 64), c = Q6_V_valign_VVR(v2, v1, 64), e = Q6_V_valign_VVR(v3, v2, 64);
            HVX_Vector o[4], u[4];
            il4(v0, a, v1, c, o);
            il4(v1, c, v2, e, u);
            uint8_t *__restrict d = B + ((size_t)(yy * tpr + (g >> 4)) * NP * 16 + (g & 15)) * 128;
            vst(d, o[0]); vst(d + TILE, o[1]); vst(d + 2 * TILE, o[2]); vst(d + 3 * TILE, o[3]);
            vst(d + 4 * TILE, u[0]); vst(d + 5 * TILE, u[1]);
            v0 = v2;
        }
        return;
    }
    for (int g = g0; g < g1; g++) {
        const uint8_t *px = row + (size_t)(4 * g) * C;
        uint8_t *d = g_q8deep ? B + ((size_t)(yy * tpr + (g >> 4)) * NP * 16 + (g & 15)) * 128 : B + ((size_t)yy * Wgp + g) * 128;
        if (C == 64) {
            HVX_Vector o[4], u[4];
            il4(vldu(px), vldu(px + 64), vldu(px + 128), vldu(px + 192), o);
            il4(vldu(px + 128), vldu(px + 192), vldu(px + 256), vldu(px + 320), u);
            vst(d, o[0]); vst(d + pl, o[1]); vst(d + 2 * pl, o[2]); vst(d + 3 * pl, o[3]);
            vst(d + 4 * pl, u[0]); vst(d + 5 * pl, u[1]);
            continue;
        }
        const int A = (g_q8v & Q8V_ALGN) && !(((uintptr_t)px | (uint32_t)C) & 127);
        for (int kw = 0; kw < 3; kw++) {
            const uint8_t *q = px + (size_t)kw * C;
            for (int j = 0; j < C; j += 128) {
                HVX_Vector o[4];
                if (A) il4(vld(q + j), vld(q + C + j), vld(q + 2 * C + j), vld(q + 3 * C + j), o);
                else il4(vldu(q + j), vldu(q + C + j), vldu(q + 2 * C + j), vldu(q + 3 * C + j), o);
                uint8_t *dd = d + (size_t)(kw * CB + (j >> 5)) * pl;
                vst(dd, o[0]); vst(dd + pl, o[1]); vst(dd + 2 * pl, o[2]); vst(dd + 3 * pl, o[3]);
            }
        }
    }
}

/* HMX on the phase layout: row tiles [0, nrt) x column tiles [0, nct); k-tiles in weight order (kh, kw, cb) */
static void hmx_run_ph(const uint8_t *B, const uint8_t *W, const uint8_t *banks, int nbank, uint8_t *Cout, int nrt, int nct,
                       int CB, int Wgp, int PL, int np)
{
    const int tpr = Wgp >> 4; UT_HOPEN();
    const uint32_t orng = 0x3Fu << 5, ar = 2047, wr = mbh_wt_range(WT8);
    const uint32_t ard = 2048u * 3 * CB - 1, wrd = mbh_wt_range(3 * CB * WT8);
    const int kt = 9 * CB;
    const size_t pl = (size_t)PL * 128;
    for (int c = 0; c < nct; c++) {
        if (g_wslot) { uint64_t tw = g_q8cur ? mbh_qt() : 0; mbh_dma_wait(g_wslot[c]); if (g_q8cur) g_q8cur[4] += mbh_qt() - tw; }
        const uint8_t *w0 = W + (size_t)c * kt * WT8, *bk = banks + (size_t)c * nbank * BANK;
        for (int r = 0; r < nrt; r++) {
            uint8_t *o = Cout + ((size_t)r * nct + c) * np * TILE;
            const uint8_t *wk = w0;
            __asm__ volatile("mxclracc\n" ::: "memory");
            for (int kh = 0; kh < 3; kh++) {
                const int oyr = r / tpr, j = r - oyr * tpr;
                if (g_q8deep) {
                    const uint8_t *a0 = B + (size_t)((oyr + kh) * tpr + j) * 3 * CB * TILE;
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                     ::"r"(a0), "r"(ard), "r"(wk), "r"(wrd) : "memory");
                    wk += 3 * CB * WT8;
                    continue;
                }
                const uint8_t *a0 = B + ((size_t)(oyr + kh) * Wgp + 16 * j) * 128;
                for (int q = 0; q < 3 * CB; q++, wk += WT8)
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                     ::"r"(a0 + q * pl), "r"(ar), "r"(wk), "r"(wr) : "memory");
            }
            if (np == 1) {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
            } else {
                mbh_bias_bank(bk);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
                mbh_bias_bank(bk + BANK);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + TILE), "r"(orng) : "memory");
            }
        }
    }
    MBH_SYNCHT();
}

/* pack 8 groups (32 rows) of output row (oy) starting at group g0: fast path for C % 32 == 0 */
static inline __attribute__((always_inline)) void pack_fast_body(const mbh_op *op, const cv_blk *b, int r, int g0, int g1, const int A);
static inline __attribute__((always_inline)) void pack_fast_unit(const mbh_op *op, const cv_blk *b, int r, int g0, int g1)
{
    /* Q8V_ALGN: aligned loads when the unit's first row pointer, the row pitch and the pixel step are 128-aligned
     * (unaligned VTCM loads cost about 2.8x: dconv im2col 110 -> 39 us) */
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], S = op->ip[8], P = op->ip[9];
    const int rowb = (IW + 2 * pin) * C, oy = b->oy0 + r;
    const uint8_t *p0 = b->slab + (size_t)(oy * S - P + pin - b->y0) * rowb + (size_t)(4 * g0 * S - P + pin) * C;
    if ((g_q8v & Q8V_ALGN) && !(((uintptr_t)p0 | (uint32_t)rowb | (uint32_t)(S * C) | (uint32_t)(4 * S * C)) & 127)) pack_fast_body(op, b, r, g0, g1, 1);
    else pack_fast_body(op, b, r, g0, g1, 0);
}
static inline __attribute__((always_inline)) void pack_fast_body(const mbh_op *op, const cv_blk *b, int r, int g0, int g1, const int A)
{
#define LDA(p) (A ? vld(p) : vldu(p))
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], KW = op->ip[7], S = op->ip[8], P = op->ip[9];
    const int OW = op->ip[11], kt = op->ip[17], IWp = IW + 2 * pin, L = KW * C, rowb = IWp * C, gs = 4 * S * C, rs = S * C;
    const int oy = b->oy0 + r;
    const uint8_t *p0 = b->slab + (size_t)(oy * S - P + pin - b->y0) * rowb + (size_t)(4 * g0 * S - P + pin) * C;
    const int mrow = r * OW + 4 * g0;
    const int ktr = L >> 5;                                     /* k-tiles per kernel row */
    for (int g = g0; g < g1; g++, p0 += gs) {
        const int m = mrow + 4 * (g - g0);
        uint8_t *__restrict tb = b->tiles + (size_t)(m >> 6) * kt * TILE + ((m & 63) >> 2) * 128;
        for (int kh = 0; kh < KH; kh++) {
            const uint8_t *q = p0 + (size_t)kh * rowb;
            uint8_t *__restrict t = tb + (size_t)kh * ktr * TILE;
            int j = 0;
            for (; j + 256 <= L; j += 256) {                    /* two independent interleaves per step */
                HVX_Vector o[4], u[4];
                il4(LDA(q + j), LDA(q + rs + j), LDA(q + 2 * rs + j), LDA(q + 3 * rs + j), o);
                il4(LDA(q + j + 128), LDA(q + rs + j + 128), LDA(q + 2 * rs + j + 128), LDA(q + 3 * rs + j + 128), u);
                uint8_t *tt = t + (size_t)(j >> 5) * TILE;
                vst(tt, o[0]); vst(tt + TILE, o[1]); vst(tt + 2 * TILE, o[2]); vst(tt + 3 * TILE, o[3]);
                vst(tt + 4 * TILE, u[0]); vst(tt + 5 * TILE, u[1]); vst(tt + 6 * TILE, u[2]); vst(tt + 7 * TILE, u[3]);
            }
            if (j + 128 <= L) {
                HVX_Vector o[4];
                il4(LDA(q + j), LDA(q + rs + j), LDA(q + 2 * rs + j), LDA(q + 3 * rs + j), o);
                uint8_t *tt = t + (size_t)(j >> 5) * TILE;
                vst(tt, o[0]); vst(tt + TILE, o[1]); vst(tt + 2 * TILE, o[2]); vst(tt + 3 * TILE, o[3]);
                j += 128;
            }
            if (j < L) {                                        /* 64-byte tail (C = 64 runs) */
                HVX_Vector o[4];
                il4(LDA(q + j), LDA(q + rs + j), LDA(q + 2 * rs + j), LDA(q + 3 * rs + j), o);
                uint8_t *tt = t + (size_t)(j >> 5) * TILE;
                vst(tt, o[0]); vst(tt + TILE, o[1]);
            }
        }
    }
#undef LDA
}

/* generic pack (stem, small C): the 4 rows of a group are assembled in per-worker staging from KH runs of KW*C bytes
 * (ascending unaligned stores; the tail garbage of a run is overwritten by the next run, the last tail meets zero
 * weights), then interleaved */
static inline __attribute__((always_inline)) void pack_gen_unit(const mbh_op *op, const cv_blk *b, int r, int g0, int g1, uint8_t *st)
{
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], KW = op->ip[7], S = op->ip[8], P = op->ip[9];
    const int OW = op->ip[11], Kp = op->ip[16], kt = op->ip[17], IWp = IW + 2 * pin, L = KW * C, rowb = IWp * C;
    const int Ks = Kp + 128, oy = b->oy0 + r;
    const uint8_t *p0 = b->slab + (size_t)(oy * S - P + pin - b->y0) * rowb + (size_t)(4 * g0 * S - P + pin) * C;
    for (int g = g0; g < g1; g++) {
        const int m = r * OW + 4 * g;
        for (int i = 0; i < 4; i++) {
            const uint8_t *s0 = p0 + (size_t)(4 * (g - g0) + i) * S * C;
            uint8_t *d = st + (size_t)i * Ks;
            for (int kh = 0; kh < KH; kh++)
                for (int j = 0; j < L; j += 128) vstu(d + kh * L + j, vldu(s0 + (size_t)kh * rowb + j));
        }
        uint8_t *tb = b->tiles + (size_t)(m >> 6) * kt * TILE + ((m & 63) >> 2) * 128;
        for (int k = 0; k < Kp; k += 128) {
            HVX_Vector o[4];
            il4(vldu(st + k), vldu(st + Ks + k), vldu(st + 2 * Ks + k), vldu(st + 3 * Ks + k), o);
            uint8_t *tt = tb + (size_t)(k >> 5) * TILE;
            vst(tt, o[0]);
            if (k + 32 < Kp) vst(tt + TILE, o[1]);
            if (k + 64 < Kp) vst(tt + 2 * TILE, o[2]);
            if (k + 96 < Kp) vst(tt + 3 * TILE, o[3]);
        }
    }
}

/* Q8V_OUTF: the residual epilogue of out_group / out_group_dio straight from the int16 registers of the tile
 * reassembly (no int16 staging store + reload). The flat element stream of the 4 rows (64 int16 per chunk, chunk k =
 * row i * N / 64 + p) is consumed in the same chunk pairs as the staged loop, with the same arithmetic. */
static inline __attribute__((always_inline)) void res_pair(HVX_Vector v0, HVX_Vector v1, const uint8_t *sb, int e, int mode,
                                                            uint8_t *o8, int RR, int pre, HVX_Vector rnd)
{
    HVX_Vector s0, s1;
    const int A = (g_q8v & Q8V_AL2) && !(((uintptr_t)(sb + (mode == 2 ? e : 2 * e)) | (uintptr_t)(o8 + e)) & 127);   /* aligned access */
    if (mode == 2) {
        const HVX_Vector sx = A ? vld(sb + e) : vldu(sb + e);
        HVX_VectorPair xw = Q6_W_vshuff_VVR(Q6_V_vzero(), sx, -1);
        s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), RR);
        s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre), RR);
    } else {
        const int16_t *sv = (const int16_t *)sb;
        if (A) { s0 = vld(sv + e); s1 = vld(sv + e + 64); } else { s0 = vldu(sv + e); s1 = vldu(sv + e + 64); }
    }
    HVX_Vector t0 = Q6_Vh_vadd_VhVh_sat(v0, s0), t1 = Q6_Vh_vadd_VhVh_sat(v1, s1);
    t0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t0, rnd), KV);
    t1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t1, rnd), KV);
    if (A) vst(o8 + e, Q6_Vub_vpack_VhVh_sat(t1, t0));
    else vstu(o8 + e, Q6_Vub_vpack_VhVh_sat(t1, t0));
}
static inline __attribute__((always_inline)) void out_res_fused(const mbh_op *op, const uint8_t *T, int nct, int rt, int gi,
                                                                 const uint8_t *sb, uint8_t *o8)
{
    const int mode = op->ip[1], N = op->ip[12], R = op->ip[20], q = op->ip[21];
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    const uint8_t *t0 = T + (size_t)rt * nct * 2 * TILE + gi * 128;
#define XY(p, X, Y) do { const uint8_t *ta = t0 + (size_t)(2 * (p)) * 2 * TILE, *tb = ta + 2 * TILE; \
        HVX_VectorPair ua = Q6_W_vshuff_VVR(vld(ta + TILE), vld(ta), -1), ub = Q6_W_vshuff_VVR(vld(tb + TILE), vld(tb), -1); \
        X = Q6_W_vshuff_VVR(Q6_V_lo_W(ub), Q6_V_lo_W(ua), -64); Y = Q6_W_vshuff_VVR(Q6_V_hi_W(ub), Q6_V_hi_W(ua), -64); } while (0)
    if (nct == 2) {
        HVX_VectorPair X, Y;
        XY(0, X, Y);
        res_pair(Q6_V_lo_W(X), Q6_V_hi_W(X), sb, 0, mode, o8, RR, pre, rnd);
        res_pair(Q6_V_lo_W(Y), Q6_V_hi_W(Y), sb, 128, mode, o8, RR, pre, rnd);
        return;
    }
    for (int qq = 0; qq < nct / 4; qq++) {
        HVX_VectorPair X0, Y0, X1, Y1;
        XY(2 * qq, X0, Y0);
        XY(2 * qq + 1, X1, Y1);
        res_pair(Q6_V_lo_W(X0), Q6_V_lo_W(X1), sb, 128 * qq, mode, o8, RR, pre, rnd);
        res_pair(Q6_V_hi_W(X0), Q6_V_hi_W(X1), sb, N + 128 * qq, mode, o8, RR, pre, rnd);
        res_pair(Q6_V_lo_W(Y0), Q6_V_lo_W(Y1), sb, 2 * N + 128 * qq, mode, o8, RR, pre, rnd);
        res_pair(Q6_V_hi_W(Y0), Q6_V_hi_W(Y1), sb, 3 * N + 128 * qq, mode, o8, RR, pre, rnd);
    }
#undef XY
}

/* tiles -> NHWC staging (u8 / int16); ADD modes: + residual, ReLU, uint8. One 4-row group g. */
static inline __attribute__((always_inline)) void out_group(const mbh_op *op, const cv_ctx *x, int g, int rt, int gi)
{
    const int mode = op->ip[1], N = op->ip[12], nct = N >> 5, R = op->ip[20], q = op->ip[21];
    const int rs = mode == 0 ? N : 2 * N;
    uint8_t *d = x->ost + (size_t)g * 4 * rs;
    if (mode == 0) { asm_u8t(x->otiles, nct, 1, 0, rt, gi, d, rs); return; }
    if (mode >= 2 && (g_q8v & Q8V_OUTF)) {
        const size_t mf = (size_t)4 * g;
        out_res_fused(op, x->otiles, nct, rt, gi, x->sk + mf * (mode == 2 ? N : 2 * N), x->ost8 + mf * N);
        return;
    }
    asm_i16(x->otiles, nct, rt, gi, d, rs);
    if (mode == 1) return;
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    /* the 4 rows of the group are contiguous in the int16 staging (stride 2N), the skip rows and the u8 rows (stride N):
     * one flat loop over 4N elements */
    const int16_t *vm = (const int16_t *)d;
    const size_t m0 = (size_t)4 * g;
    uint8_t *o8 = x->ost8 + m0 * N;
    for (int e = 0; e < 4 * N; e += 128) {
        HVX_Vector v0 = vld(vm + e), v1 = vld(vm + e + 64), s0, s1;
        if (mode == 2) {                                       /* identity: u8 x -> sat16((x R + 2^(q-1)) >> q) */
            const HVX_Vector sx = vldu(x->sk + m0 * N + e);
            HVX_VectorPair xw = Q6_W_vshuff_VVR(Q6_V_vzero(), sx, -1);      /* zero-extended u16, natural order */
            HVX_Vector x0 = Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), x1 = Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre);
            s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x0, RR);
            s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x1, RR);
        } else {
            const int16_t *sv = (const int16_t *)(x->sk + m0 * 2 * N);
            s0 = vldu(sv + e); s1 = vldu(sv + e + 64);
        }
        HVX_Vector t0 = Q6_Vh_vadd_VhVh_sat(v0, s0), t1 = Q6_Vh_vadd_VhVh_sat(v1, s1);
        t0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t0, rnd), KV);
        t1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t1, rnd), KV);
        vstu(o8 + e, Q6_Vub_vpack_VhVh_sat(t1, t0));
    }
}

/* direct-I/O variant (Q8X_DIO): output pixels written in place in the arena tensor, residual skip read in place.
 * Same arithmetic as out_group. */
static inline __attribute__((always_inline)) void out_group_dio(const mbh_op *op, const cv_ctx *x, int g, int rt, int gi, int oy, int ox)
{
    const int mode = op->ip[1], N = op->ip[12], nct = N >> 5, R = op->ip[20], q = op->ip[21];
    const int OW = op->ip[11], m0 = 4 * g;
    const int rs = mode == 0 ? N : 2 * N;
    uint8_t *yo = NULL;
    const uint8_t *skp = NULL;
    if (x->yd) yo = x->yd + ((size_t)(oy + op->ip[15]) * (OW + 2 * op->ip[15]) + ox + op->ip[15]) * op->ip[13];
    if (x->skd) skp = x->skd + ((size_t)(oy + op->ip[19]) * (OW + 2 * op->ip[19]) + ox + op->ip[19]) * op->ip[18];
    uint8_t *d = x->ost + (size_t)g * 4 * rs;
    if (mode == 0) {
        if (nct == 2) {                                         /* N = 64: the group's 256 bytes, maybe 64-misaligned */
            const uint8_t *t0 = x->otiles + (size_t)rt * 2 * TILE + gi * 128;
            HVX_VectorPair p = Q6_W_vshuff_VVR(vld(t0 + TILE), vld(t0), -32);
            vstu(yo, Q6_V_lo_W(p)); vstu(yo + 128, Q6_V_hi_W(p));
        } else asm_u8t(x->otiles, nct, 1, 0, rt, gi, yo, rs);
        return;
    }
    if (mode == 1) { asm_i16(x->otiles, nct, rt, gi, yo ? yo : d, rs); return; }
    if (g_q8v & Q8V_OUTF) {
        out_res_fused(op, x->otiles, nct, rt, gi, skp ? skp : x->sk + (size_t)m0 * (mode == 2 ? N : 2 * N), yo ? yo : x->ost8 + (size_t)m0 * N);
        return;
    }
    asm_i16(x->otiles, nct, rt, gi, d, rs);
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    const int16_t *vm = (const int16_t *)d;
    uint8_t *o8 = yo ? yo : x->ost8 + (size_t)m0 * N;
    const uint8_t *sb = skp ? skp : x->sk + (size_t)m0 * (mode == 2 ? N : 2 * N);
    for (int e = 0; e < 4 * N; e += 128) {
        HVX_Vector v0 = vld(vm + e), v1 = vld(vm + e + 64), s0, s1;
        if (mode == 2) {
            const HVX_Vector sx = vldu(sb + e);
            HVX_VectorPair xw = Q6_W_vshuff_VVR(Q6_V_vzero(), sx, -1);
            HVX_Vector x0 = Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), x1 = Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre);
            s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x0, RR);
            s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x1, RR);
        } else {
            const int16_t *sv = (const int16_t *)sb;
            s0 = vldu(sv + e); s1 = vldu(sv + e + 64);
        }
        HVX_Vector t0 = Q6_Vh_vadd_VhVh_sat(v0, s0), t1 = Q6_Vh_vadd_VhVh_sat(v1, s1);
        t0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t0, rnd), KV);
        t1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t1, rnd), KV);
        vstu(o8 + e, Q6_Vub_vpack_VhVh_sat(t1, t0));
    }
}

/* RT output of a generic conv (mode 0 u8 tiles -> u8 planes; mode 1 int16 lo / hi tiles -> int16 planes, 64-byte
 * pixels): the HMX tile vector of 4 pixels x 32 channels is already the plane layout, no shuffle (mode 0) */
static inline __attribute__((always_inline)) void out_group_rt(const mbh_op *op, const cv_ctx *x, int rt, int gi, int oy, int ox)
{
    const int mode = op->ip[1], nct = op->ip[12] >> 5;
    if (mode == 0) {
        const uint8_t *t0 = x->otiles + (size_t)rt * nct * TILE + gi * 128;
        uint8_t *d = x->rtY + (size_t)(oy + 1) * x->rtRS + (size_t)(ox + x->rtphi) * 32;
        for (int c = 0; c < nct; c++) vst(d + c * x->rtPS, vld(t0 + (size_t)c * TILE));
    } else {
        const uint8_t *t0 = x->otiles + (size_t)rt * nct * 2 * TILE + gi * 128;
        uint8_t *d = x->rtY + (size_t)(oy + 1) * x->rtRS + (size_t)(ox + x->rtphi) * 64;
        for (int c = 0; c < nct; c++) {
            const uint8_t *tc = t0 + (size_t)c * 2 * TILE;
            HVX_VectorPair P = Q6_W_vshuff_VVR(vld(tc + TILE), vld(tc), -1);
            vst(d + c * x->rtPS, Q6_V_lo_W(P)); vst(d + c * x->rtPS + 128, Q6_V_hi_W(P));
        }
    }
}

/* fused downsample (Q8V_DSF): 1x1 conv on k-tiles [k0, k0 + dk) of the conv's im2col tiles [r][kt], int16 out
 * (2 planes) */
static void hmx_run_ds(const uint8_t *A, int kt, int k0, int dk, const uint8_t *W, const uint8_t *banks, uint8_t *C, int nrt, int nct)
{
    const uint32_t orng = 0x3Fu << 5, ar = 2048u * dk - 1, wr = mbh_wt_range(dk * WT8); UT_HOPEN();
    for (int c = 0; c < nct; c++) {
        const uint8_t *b0 = W + (size_t)c * dk * WT8, *bk = banks + (size_t)c * 2 * BANK;
        for (int r = 0; r < nrt; r++) {
            uint8_t *o = C + ((size_t)r * nct + c) * 2 * TILE;
            __asm__ volatile("mxclracc\n" ::: "memory");
            __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                             ::"r"(A + ((size_t)r * kt + k0) * TILE), "r"(ar), "r"(b0), "r"(wr) : "memory");
            mbh_bias_bank(bk);
            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
            mbh_bias_bank(bk + BANK);
            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + TILE), "r"(orng) : "memory");
        }
    }
    MBH_SYNCHT();
}

/* stem32 layout (7x7 stride 2, C = 1 or 4, pad 3): K is (kh, 32 slots of (kw, c)), so the k-tile kh of output group g
 * (pixels 4g..4g+3 of an output row) only needs input row y = 2 oy + kh: P[yy][g] (128 bytes) = the 4-row interleave of
 * the 32-byte windows starting at input pixel 8g + 2i. One interleave serves 4 groups (its 4 output vectors are the
 * windows 32, 64, 96 bytes further on: groups g + 4j for C = 1, g + j for C = 4). HMX reads P directly (row tiles are
 * 16 groups of one output row: OW % 64 == 0). */
static int g_ststr;                     /* Q8V_STD: tile stride of a column tile of the stem pack buffer (0: row-major [yy][g]) */
static inline __attribute__((always_inline)) void stem_unit(const mbh_op *op, const cv_blk *b, int yy, int g0, int Wg)
{
    const int IW = op->ip[3], C = op->ip[4], rowb = (IW + 6) * C;
    const uint8_t *row = b->slab + (size_t)yy * rowb;
    uint8_t *d = g_ststr ? b->tiles + ((size_t)(g0 >> 4) * g_ststr + yy) * TILE + (g0 & 15) * 128 : b->tiles + ((size_t)yy * Wg + g0) * 128;
    if (g_q8v & Q8V_STAL) {             /* the unit's windows from 2 (C = 1) or 5 (C = 4) loads + valign */
        if (C == 1) {
            const uint8_t *q0 = row + 8 * g0;
            const HVX_Vector U0 = vldu(q0), U1 = vldu(q0 + 128);
            for (int g = 0; g < 4; g++) {
                HVX_Vector o[4];
                il4(Q6_V_valign_VVR(U1, U0, 8 * g), Q6_V_valign_VVR(U1, U0, 8 * g + 2), Q6_V_valign_VVR(U1, U0, 8 * g + 4), Q6_V_valign_VVR(U1, U0, 8 * g + 6), o);
                vst(d + g * 128, o[0]); vst(d + (g + 4) * 128, o[1]); vst(d + (g + 8) * 128, o[2]); vst(d + (g + 12) * 128, o[3]);
            }
        } else {
            const uint8_t *q0 = row + 32 * g0;
            HVX_Vector U[5];
            for (int i = 0; i < 5; i++) U[i] = vldu(q0 + 128 * i);
            for (int a = 0; a < 4; a++) {
                HVX_Vector o[4];
                il4(U[a], Q6_V_valign_VVR(U[a + 1], U[a], 8), Q6_V_valign_VVR(U[a + 1], U[a], 16), Q6_V_valign_VVR(U[a + 1], U[a], 24), o);
                const int g = 4 * a;
                vst(d + g * 128, o[0]); vst(d + (g + 1) * 128, o[1]); vst(d + (g + 2) * 128, o[2]); vst(d + (g + 3) * 128, o[3]);
            }
        }
        return;
    }
    if (C == 1) {
        for (int g = 0; g < 4; g++) {
            const uint8_t *q = row + 8 * (g0 + g);
            HVX_Vector o[4];
            il4(vldu(q), vldu(q + 2), vldu(q + 4), vldu(q + 6), o);
            vst(d + g * 128, o[0]); vst(d + (g + 4) * 128, o[1]); vst(d + (g + 8) * 128, o[2]); vst(d + (g + 12) * 128, o[3]);
        }
    } else {
        for (int g = 0; g < 16; g += 4) {
            const uint8_t *q = row + 32 * (g0 + g);
            HVX_Vector o[4];
            il4(vldu(q), vldu(q + 8), vldu(q + 16), vldu(q + 24), o);
            vst(d + g * 128, o[0]); vst(d + (g + 1) * 128, o[1]); vst(d + (g + 2) * 128, o[2]); vst(d + (g + 3) * 128, o[3]);
        }
    }
}

/* Q8V_ST2 (C = 1): base j of a block = the 4-row byte interleave of input rows 2 j .. 2 j + 3 (as a C = 4 row: pixel x
 * holds rows 2j..2j+3 at column x), packed like the C = 4 stem: P[j][g] = 4 pixels x 32 slots (kw * 4 + kh'). Output
 * row oyr of the block uses k-tile 0 at base oyr (kh 0..3) and k-tile 1 at base oyr + 2 (kh 4..7; kh 7 has zero
 * weights). */
static inline __attribute__((always_inline)) void stem_unit2(const cv_blk *b, int rowb, int j, int g0, int Wg)
{
    const uint8_t *q = b->slab + (size_t)(2 * j) * rowb + 8 * g0;
    uint8_t *d = b->tiles + ((size_t)j * Wg + g0) * 128;
    HVX_Vector U[8];
    il4(vldu(q), vldu(q + rowb), vldu(q + 2 * rowb), vldu(q + 3 * rowb), U);
    il4(vldu(q + 128), vldu(q + 128 + rowb), vldu(q + 128 + 2 * rowb), vldu(q + 128 + 3 * rowb), U + 4);
    for (int a = 0; a < 4; a++) {
        HVX_Vector o[4];
        il4(U[a], Q6_V_valign_VVR(U[a + 1], U[a], 8), Q6_V_valign_VVR(U[a + 1], U[a], 16), Q6_V_valign_VVR(U[a + 1], U[a], 24), o);
        const int g = 4 * a;
        vst(d + g * 128, o[0]); vst(d + (g + 1) * 128, o[1]); vst(d + (g + 2) * 128, o[2]); vst(d + (g + 3) * 128, o[3]);
    }
}
static void hmx_run_st2(const uint8_t *Pp, const uint8_t *W, const uint8_t *banks, uint8_t *Cout, int nrt, int nct, int Wg)
{
    const uint32_t orng = 0x3Fu << 5, ar = 2047, wr = mbh_wt_range(WT8); UT_HOPEN();
    const int tpr = Wg >> 4;
    for (int c = 0; c < nct; c++) {
        const uint8_t *w0 = W + (size_t)c * 2 * WT8, *bk = banks + (size_t)c * BANK;
        for (int r = 0; r < nrt; r++) {
            const int oyr = r / tpr, j = r - oyr * tpr;
            const uint8_t *a0 = Pp + ((size_t)oyr * Wg + 16 * j) * 128;
            __asm__ volatile("mxclracc\n" ::: "memory");
            __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                             ::"r"(a0), "r"(ar), "r"(w0), "r"(wr) : "memory");
            __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                             ::"r"(a0 + (size_t)2 * Wg * 128), "r"(ar), "r"(w0 + WT8), "r"(wr) : "memory");
            mbh_bias_bank(bk);
            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(Cout + ((size_t)r * nct + c) * TILE), "r"(orng) : "memory");
        }
    }
    MBH_SYNCHT();
}

static void hmx_run_st(const uint8_t *Pp, const uint8_t *W, const uint8_t *banks, uint8_t *Cout, int nrt, int nct, int Wg)
{
    const uint32_t orng = 0x3Fu << 5, ar = 2047, wr = mbh_wt_range(WT8); UT_HOPEN();
    const int tpr = Wg >> 4;
    for (int c = 0; c < nct; c++) {
        if (g_wslot) { uint64_t tw = g_q8cur ? mbh_qt() : 0; mbh_dma_wait(g_wslot[c]); if (g_q8cur) g_q8cur[4] += mbh_qt() - tw; }
        const uint8_t *w0 = W + (size_t)c * 7 * WT8, *bk = banks + (size_t)c * BANK;
        for (int r = 0; r < nrt; r++) {
            const int oyr = r / tpr, j = r - oyr * tpr;
            __asm__ volatile("mxclracc\n" ::: "memory");
            if (g_ststr) {                  /* Q8V_STD: the 7 kh tiles are consecutive */
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(Pp + ((size_t)j * g_ststr + 2 * oyr) * TILE), "r"(7u * TILE - 1), "r"(w0), "r"(mbh_wt_range(7 * WT8)) : "memory");
            } else {
            const uint8_t *a0 = Pp + ((size_t)(2 * oyr) * Wg + 16 * j) * 128;
            for (int kh = 0; kh < 7; kh++)
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(a0 + (size_t)kh * Wg * 128), "r"(ar), "r"(w0 + kh * WT8), "r"(wr) : "memory");
            }
            mbh_bias_bank(bk);
            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(Cout + ((size_t)r * nct + c) * TILE), "r"(orng) : "memory");
        }
    }
    MBH_SYNCHT();
}

/* fused 3x3 stride-2 maxpool (pad 1) of the stem's uint8 rows: pooled row pr of the block = max of stem rows 2pr - 1,
 * 2pr, 2pr + 1 (row -1 of the block = the previous block's last row, zero at the top; values are >= 0, so the zero
 * padding equals the reference's -inf padding) */
static void pool_unit(const mbh_op *op, const cv_ctx *x, int pr, int w)
{
    const int OW = op->ip[11], C = op->ip[12], POW = OW >> 1, rb = OW * C;
    const uint8_t *r1 = x->pcur + (size_t)(2 * pr) * rb, *r2 = r1 + rb;
    const uint8_t *r0 = pr > 0 ? r1 - rb : x->pprev;
    uint8_t *vm = x->vmx + (size_t)w * (rb + 512) + 128;          /* 128 zero bytes in front: column -1 */
    vst(vm - 128, Q6_V_vzero());
    if (r0)
        for (int j = 0; j < rb; j += 128) vst(vm + j, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vld(r1 + j), vld(r2 + j)), vld(r0 + j)));
    else
        for (int j = 0; j < rb; j += 128) vst(vm + j, Q6_Vub_vmax_VubVub(vld(r1 + j), vld(r2 + j)));
    uint8_t *o = x->pdst + (size_t)pr * (POW * C + 128);
    for (int q = 0; q < POW; q++) {
        const uint8_t *p = vm + (size_t)(2 * q - 1) * C;
        vstu(o + (size_t)q * C, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vldu(p), vldu(p + C)), vldu(p + 2 * C)));
    }
}

static void cv_task(void *vc, int w, int nw)
{
    (void)nw;
    cv_ctx *x = vc;
    const mbh_op *op = x->op;
    const int Kp = op->ip[16], gpr = op->ip[11] >> 2;
    uint8_t *st = x->pk.stage ? x->pk.stage + (size_t)w * 4 * (Kp + 128) : NULL;
    const int tot = x->npk + x->nout + x->npool + x->nxp;
    uint64_t tu[3] = {0, 0, 0};
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= tot) break;
        const uint64_t tq = g_q8cur ? mbh_qt() : 0;
        const int ty = u < x->npk ? 0 : u >= x->npk + x->nout + x->npool ? 0 : u >= x->npk + x->nout ? 2 : 1;
        if (u >= x->npk + x->nout + x->npool) {    /* Q8V_XPK: the next conv's block-0 pack unit */
            const int ux = u - x->npk - x->nout - x->npool, r = x->xr0 + ux / x->xupr, c = ux - (ux / x->xupr) * x->xupr;
            const mbh_op *b = x->xop;
            const int bg = b->ip[11] >> 2, g0 = c * 8, g1 = g0 + 8 < bg ? g0 + 8 : bg, OH = op->ip[10];
            int lo = r * b->ip[8] - b->ip[9], hi = lo + b->ip[6] - 1;
            if (lo < 0) lo = 0;
            if (hi > OH - 1) hi = OH - 1;
            for (int y = lo; y <= hi; y++)
                while (atomic_load_explicit(&x->rdone[y], memory_order_acquire) < x->oupr) MBH_PAUSE(8);
            pack_fast_unit(b, &x->xpk, r, g0, g1);
        } else if (u < x->npk) {
            const int r = u / x->upr, c = u - r * x->upr, g0 = c * 8, g1 = g0 + 8 < gpr ? g0 + 8 : gpr;
            if (x->st32) stem_unit(op, &x->pk, r, c * 16, gpr);
            else if (x->ph) phase_unit(op, &x->pk, r, g0, g1, x->PL, x->Wgp);
            else if (x->fast) pack_fast_unit(op, &x->pk, r, g0, g1);
            else pack_gen_unit(op, &x->pk, r, g0, g1, st);
        } else if (u >= x->npk + x->nout) {
            pool_unit(op, x, u - x->npk - x->nout, w);
        } else {
            /* out unit = (block row, 4 groups); raster tiles, or row-aligned tiles of the phase layout */
            const int ou = u - x->npk, r = ou / x->oupr, c = ou - r * x->oupr, gg0 = 4 * c, gg1 = gg0 + 4 < gpr ? gg0 + 4 : gpr;
            if (x->rtY)
                for (int gg = gg0; gg < gg1; gg++) {
                    const int G = r * gpr + gg;
                    if (x->tpr) out_group_rt(op, x, r * x->tpr + (gg >> 4), gg & 15, x->ooy0 + r, 4 * gg);
                    else out_group_rt(op, x, G >> 4, G & 15, x->ooy0 + r, 4 * gg);
                }
            else if (x->yd || x->skd)
                for (int gg = gg0; gg < gg1; gg++) {
                    const int G = r * gpr + gg;
                    if (x->tpr) out_group_dio(op, x, G, r * x->tpr + (gg >> 4), gg & 15, x->ooy0 + r, 4 * gg);
                    else out_group_dio(op, x, G, G >> 4, G & 15, x->ooy0 + r, 4 * gg);
                }
            else
                for (int gg = gg0; gg < gg1; gg++) {
                    const int G = r * gpr + gg;
                    if (x->tpr) out_group(op, x, G, r * x->tpr + (gg >> 4), gg & 15);
                    else out_group(op, x, G, G >> 4, G & 15);
                }
            if (x->dsY) {                      /* fused downsample: int16 tiles -> its NHWC rows (raster tiles) */
                const int N = op->ip[12];
                for (int gg = gg0; gg < gg1; gg++) {
                    const int G = r * gpr + gg;
                    asm_i16(x->dso, N >> 5, G >> 4, G & 15, x->dsY + ((size_t)(x->ooy0 + r) * op->ip[11] + 4 * gg) * 2 * N, 2 * N);
                }
            }
            if (x->rdone) atomic_fetch_add_explicit(&x->rdone[x->ooy0 + r], 1, memory_order_release);
        }
        if (g_q8cur) tu[ty] += mbh_qt() - tq;
    }
    if (g_q8cur) for (int i = 0; i < 3; i++) if (tu[i]) __atomic_fetch_add(&g_q8cur[9 + i], tu[i], __ATOMIC_RELAXED);
}


/* ======================= RT layout (option bit 6): row-tiled "cm" planes, activation:above:cm =======================
 * Tensor: [cb][H + 2 rows][Tpr tiles][64 px][32 ch] (row-major tiles, the HMX :cm format), pixel x of row y at row y + 1,
 * column x + phi; pad rows and the pad columns phi - 1 and W + phi are zero, other columns are don't-care. A stride-1 3x3
 * conv computes output row oy, tile j (columns 64 j .. 64 j + 63 of the output planes, phi_out = phi_in - 1) as 3 kh x CB
 * instructions activation.ub = mxmem(in row oy + kh, tile j; range 2 tiles):above:cm with 3 weight tiles (kw): weight tile
 * kw pairs output row m with activation row m + kw (probed on the board, = the SDK model). Weights per column tile in
 * (kh, cb, kw) order (host reorders). Mode 0: the convert writes the output tile into the output planes (no HVX). Mode 2:
 * int16 tiles + HVX residual epilogue (skip phi = phi_out + 2), output RT planes or NHWC (the last conv of the chain). */
typedef struct {
    const mbh_op *op;
    const uint8_t *otl, *Sk;
    uint8_t *Y;
    int oy0, rows, Tpr, nct, outrt, OW, phout, phsk, mode;
    uint32_t PS, PSk, RSk;              /* mode 3: int16 skip planes */
    HVX_Vector mL, mR;                  /* keep-masks of the output pad-column vectors */
    int vL, vR;                         /* their vector index (column / 4) */
    int s2P;                            /* Q8V_S2F: output as parity flat planes of pitch s2P px, plane stride s2PS */
    uint32_t s2PS;
    atomic_int next;
} rt_ctx;

static void rt_epi(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    rt_ctx *x = vc;
    const mbh_op *op = x->op;
    const int R = op->ip[20], q = op->ip[21], Tpr = x->Tpr, nct = x->nct;
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q, RS = Tpr * (int)TILE, so = (x->phsk - x->phout) * 32;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    const int nu = x->rows * Tpr;
    const uint64_t tq = g_q8cur ? mbh_qt() : 0;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= nu) break;
        const int r = u / Tpr, j = u - r * Tpr, oy = x->oy0 + r;
        for (int v = 0; v < 16; v++) {
            HVX_Vector res[4];
            for (int c = 0; c < nct; c++) {
                const uint8_t *t0 = x->otl + ((size_t)(r * Tpr + j) * nct + c) * 2 * TILE + v * 128;
                HVX_VectorPair P = Q6_W_vshuff_VVR(vld(t0 + TILE), vld(t0), -1);
                HVX_Vector s0, s1;
                if (x->mode == 3) {
                    const uint8_t *sk = x->Sk + c * x->PSk + (size_t)(oy + 1) * x->RSk + (size_t)j * 2 * TILE + v * 256;
                    s0 = vld(sk); s1 = vld(sk + 128);
                } else {
                    const HVX_Vector sx = vldu(x->Sk + c * x->PS + (size_t)(oy + 1) * RS + j * TILE + v * 128 + so);
                    HVX_VectorPair xw = Q6_W_vshuff_VVR(Q6_V_vzero(), sx, -1);
                    s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), RR);
                    s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre), RR);
                }
                HVX_Vector t0v = Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P), s0), t1v = Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P), s1);
                t0v = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t0v, rnd), KV);
                t1v = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t1v, rnd), KV);
                res[c] = Q6_Vub_vpack_VhVh_sat(t1v, t0v);
            }
            const int col = j * 64 + v * 4;
            if (x->outrt) {
                for (int c = 0; c < nct; c++) {
                    HVX_Vector o = res[c];
                    if (col / 4 == x->vL) o = Q6_V_vand_VV(o, x->mL);
                    if (col / 4 == x->vR) o = Q6_V_vand_VV(o, x->mR);
                    vst(x->Y + c * x->PS + (size_t)(oy + 1) * RS + j * TILE + v * 128, o);
                }
            } else {                            /* NHWC padded (pad 1, N = 64): 4 pixels x 64 ch */
                const int x0 = col - x->phout;
                if (x0 < 0 || x0 + 4 > x->OW) continue;
                HVX_VectorPair P2 = Q6_W_vshuff_VVR(res[1], res[0], -32);
                if (nct == 2) {
                    uint8_t *d = x->Y + ((size_t)(oy + 1) * (x->OW + 2) + x0 + 1) * 64;
                    vstu(d, Q6_V_lo_W(P2)); vstu(d + 128, Q6_V_hi_W(P2));
                } else {                        /* N = 128 (asm_u8t order): 4 pixels x 128 ch */
                    HVX_VectorPair P3 = Q6_W_vshuff_VVR(res[3], res[2], -32);
                    HVX_VectorPair A = Q6_W_vshuff_VVR(Q6_V_lo_W(P3), Q6_V_lo_W(P2), -64), B = Q6_W_vshuff_VVR(Q6_V_hi_W(P3), Q6_V_hi_W(P2), -64);
                    uint8_t *d = x->Y + ((size_t)(oy + 1) * (x->OW + 2) + x0 + 1) * 128;
                    vst(d, Q6_V_lo_W(A)); vst(d + 128, Q6_V_hi_W(A)); vst(d + 256, Q6_V_lo_W(B)); vst(d + 384, Q6_V_hi_W(B));
                }
            }
        }
    }
    if (g_q8cur) __atomic_fetch_add(&g_q8cur[10], mbh_qt() - tq, __ATOMIC_RELAXED);
}

/* Q8V_EPI: the same element arithmetic as rt_epi (mode 2, nct = 2), one row tile per unit with the two column tiles
 * and the 16 pixel groups in a straight loop (no per-vector branches or reloads of the context); the two pad-column
 * vectors are masked after the tile is written */
static void rt_epi2(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    rt_ctx *x = vc;
    const mbh_op *op = x->op;
    const int R = op->ip[20], q = op->ip[21], Tpr = x->Tpr;
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q, so = (x->phsk - x->phout) * 32;
    const uint32_t RS = (uint32_t)Tpr * TILE, PS = x->PS;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1)), z = Q6_V_vzero(), mL = x->mL, mR = x->mR;
    const int nu = x->rows * Tpr, oy0 = x->oy0, outrt = x->outrt, OW = x->OW, phout = x->phout, vL = x->vL, vR = x->vR;
    const uint8_t *otl = x->otl, *Sk = x->Sk;
    uint8_t *Y = x->Y;
    const int A = (g_q8v & Q8V_EAL) && !(so & 127) && !((uintptr_t)Sk & 127);   /* aligned skip loads */
    const uint64_t tq = g_q8cur ? mbh_qt() : 0;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= nu) break;
        const int r = u / Tpr, j = u - r * Tpr, oy = oy0 + r;
        const uint8_t *__restrict t0 = otl + (size_t)(r * Tpr + j) * 2 * 2 * TILE, *__restrict t1 = t0 + 2 * TILE;
        const uint8_t *__restrict s0p = Sk + (size_t)(oy + 1) * RS + j * TILE + so, *__restrict s1p = s0p + PS;
        if (outrt) {
            uint8_t *__restrict y0 = Y + (size_t)(oy + 1) * RS + j * TILE, *__restrict y1 = y0 + PS;
#pragma clang loop unroll_count(2)
            for (int v = 0; v < 16; v++) {
                const HVX_VectorPair P0 = Q6_W_vshuff_VVR(vld(t0 + TILE + v * 128), vld(t0 + v * 128), -1);
                const HVX_VectorPair P1 = Q6_W_vshuff_VVR(vld(t1 + TILE + v * 128), vld(t1 + v * 128), -1);
                const HVX_VectorPair X0 = Q6_W_vshuff_VVR(z, (A ? vld(s0p + v * 128) : vldu(s0p + v * 128)), -1), X1 = Q6_W_vshuff_VVR(z, (A ? vld(s1p + v * 128) : vldu(s1p + v * 128)), -1);
                const HVX_Vector a0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X0), pre), RR);
                const HVX_Vector a1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X0), pre), RR);
                const HVX_Vector b0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X1), pre), RR);
                const HVX_Vector b1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X1), pre), RR);
                HVX_Vector c0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P0), a0), rnd), KV);
                HVX_Vector c1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P0), a1), rnd), KV);
                HVX_Vector d0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P1), b0), rnd), KV);
                HVX_Vector d1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P1), b1), rnd), KV);
                vst(y0 + v * 128, Q6_Vub_vpack_VhVh_sat(c1, c0));
                vst(y1 + v * 128, Q6_Vub_vpack_VhVh_sat(d1, d0));
            }
            const int vv0 = j * 16;
            if (vL >= vv0 && vL < vv0 + 16) { uint8_t *a = y0 + (vL - vv0) * 128, *b = y1 + (vL - vv0) * 128; vst(a, Q6_V_vand_VV(vld(a), mL)); vst(b, Q6_V_vand_VV(vld(b), mL)); }
            if (vR >= vv0 && vR < vv0 + 16) { uint8_t *a = y0 + (vR - vv0) * 128, *b = y1 + (vR - vv0) * 128; vst(a, Q6_V_vand_VV(vld(a), mR)); vst(b, Q6_V_vand_VV(vld(b), mR)); }
        } else {                                /* NHWC padded (pad 1, N = 64): 4 pixels x 64 ch per group */
            const int v0 = (phout - j * 64 + 3) / 4 > 0 ? (phout - j * 64 + 3) / 4 : 0;
            int v1 = (OW + phout - j * 64) / 4 + 1;
            if (v1 > 16) v1 = 16;
            for (int v = v0; v < v1; v++) {
                const int x0 = j * 64 + v * 4 - phout;
                if (x0 < 0 || x0 + 4 > OW) continue;
                const HVX_VectorPair P0 = Q6_W_vshuff_VVR(vld(t0 + TILE + v * 128), vld(t0 + v * 128), -1);
                const HVX_VectorPair P1 = Q6_W_vshuff_VVR(vld(t1 + TILE + v * 128), vld(t1 + v * 128), -1);
                const HVX_VectorPair X0 = Q6_W_vshuff_VVR(z, (A ? vld(s0p + v * 128) : vldu(s0p + v * 128)), -1), X1 = Q6_W_vshuff_VVR(z, (A ? vld(s1p + v * 128) : vldu(s1p + v * 128)), -1);
                const HVX_Vector a0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X0), pre), RR);
                const HVX_Vector a1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X0), pre), RR);
                const HVX_Vector b0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X1), pre), RR);
                const HVX_Vector b1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X1), pre), RR);
                HVX_Vector c0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P0), a0), rnd), KV);
                HVX_Vector c1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P0), a1), rnd), KV);
                HVX_Vector d0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P1), b0), rnd), KV);
                HVX_Vector d1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P1), b1), rnd), KV);
                const HVX_VectorPair P2 = Q6_W_vshuff_VVR(Q6_Vub_vpack_VhVh_sat(d1, d0), Q6_Vub_vpack_VhVh_sat(c1, c0), -32);
                uint8_t *d = Y + ((size_t)(oy + 1) * (OW + 2) + x0 + 1) * 64;
                vstu(d, Q6_V_lo_W(P2)); vstu(d + 128, Q6_V_hi_W(P2));
            }
        }
    }
    if (g_q8cur) __atomic_fetch_add(&g_q8cur[10], mbh_qt() - tq, __ATOMIC_RELAXED);
}

typedef struct { uint8_t *Y; uint32_t PS; int rows0, rows, RS, CB, vL, vR; HVX_Vector mL, mR; atomic_int next; } rtz_ctx;
static void rt_padcols(void *vc, int w, int nw)             /* mode 0: pad columns of the rows HMX wrote */
{
    (void)w; (void)nw;
    rtz_ctx *z = vc;
    for (;;) {
        const int u = atomic_fetch_add(&z->next, 1);
        if (u >= z->rows * z->CB) break;
        const int r = u / z->CB, cb = u - r * z->CB;
        uint8_t *row = z->Y + cb * z->PS + (size_t)(z->rows0 + r + 1) * z->RS;
        vst(row + z->vL * 128, Q6_V_vand_VV(vld(row + z->vL * 128), z->mL));
        vst(row + z->vR * 128, Q6_V_vand_VV(vld(row + z->vR * 128), z->mR));
    }
}

static HVX_Vector rt_keepmask(int col)                      /* 0x00 on the 32 bytes of column col % 4, 0xff elsewhere */
{
    uint8_t m[128] __attribute__((aligned(128)));
    for (int i = 0; i < 128; i++) m[i] = (i / 32 == (col & 3)) ? 0 : 0xff;
    return vld(m);
}

static const mbh_op *g_rtnext;          /* Q8V_RTNX: RT conv whose phase buffer 0 the previous RT conv issued (slot g_rtph) */
static int g_rtph;
void mbh_q8_forget(void) { g_pfop = NULL; g_rtnext = NULL; }   /* vq-rt: VTCM owner changed (mbhtp_vown.c) */
/* ---- Q8V_FRT (bit 24, round 4): flat RT planes (host q8_fpitch). A plane is one stream of 32-byte pixels with row
 * pitch P px, P = 64 m + 32 (layer 2: W = 80, P = 96, m = 1), pixel (y, x) at (y + 1) P + 32 + x; the 2048-byte HMX
 * tiles run across image rows (output tile t = stream pixels 64 t .. 64 t + 63; a block of an even number of rows
 * starts on a tile). Tap (kh, kw) of output tile t reads the input stream at 64 t + (kh - 1) P + kw - 1:
 * kh = 1 -> phase A (shift kw - 1) tile t; kh = 0 -> phase B (shift 32 + kw - 1) tile t - m - 1; kh = 2 -> phase B
 * tile t + m. Both phase buffers [tile][kw][cb] are built by 2 x 3 x CB VTCM->VTCM 2D UDMA descriptors per block; HMX
 * reads each tap with one :deep:cm instruction over the 3 CB (kw, cb) tiles, as q8_conv_rt. Gap pixels x = W .. P - 1
 * of a row (they hold x = W and the next row's x = -1) and the tail after the last row are rewritten as zero; the
 * element arithmetic is rt_epi's. */
static inline uint32_t q8_fps(int OH, int P) { return al((uint32_t)(OH + 2) * (uint32_t)P * 32 + 3 * TILE, TILE); }
typedef struct {
    const mbh_op *op;
    const uint8_t *otl, *Sk;
    uint8_t *Y;
    int t0, nt, nct, mode, outrt, OW, OH, P, phi, dsfl;
    uint32_t PS;
    atomic_int next;
} frt_ctx;

static inline __attribute__((always_inline)) void frt_tile(const frt_ctx *x, int u, const int nct, int RR, int pre, HVX_Vector rnd)
{
    const int t = x->t0 + u, P = x->P, OW = x->OW, OH = x->OH, mode = x->mode, outrt = x->outrt;
    const uint32_t PS = x->PS;
    int rel = 64 * t - P - x->phi, y = rel / P, xx = rel - y * P;
    const uint8_t *tb = x->otl + (size_t)u * nct * 2 * TILE;
    uint8_t *Y = x->Y;
    const HVX_Vector z = Q6_V_vzero();
    for (int v = 0; v < 16; v++, xx += 4) {
        if (xx >= P) { xx -= P; y++; }
        const size_t px = (size_t)64 * t + 4 * v;
        if (xx >= OW || y >= OH) {
            if (outrt) for (int c = 0; c < nct; c++) vst(Y + c * PS + px * 32, z);
            continue;
        }
        if (mode == 0) continue;
        HVX_Vector res[4];
        for (int c = 0; c < nct; c++) {
            const uint8_t *tc = tb + (size_t)c * 2 * TILE + v * 128;
            const HVX_VectorPair Pp = Q6_W_vshuff_VVR(vld(tc + TILE), vld(tc), -1);
            HVX_Vector s0, s1;
            if (mode == 3) {                /* int16 skip = the fused downsample's HMX tiles, dense raster [tile][ct][lo, hi] */
                const int mm = y * OW + xx;
                const uint8_t *sk = x->dsfl ? x->Sk + ((size_t)t * nct + c) * 2 * TILE + v * 128     /* flat tiles (Q8V_S2F) */
                                            : x->Sk + ((size_t)(mm >> 6) * nct + c) * 2 * TILE + ((mm & 63) >> 2) * 128;
                const HVX_VectorPair S = Q6_W_vshuff_VVR(vld(sk + TILE), vld(sk), -1);
                s0 = Q6_V_lo_W(S); s1 = Q6_V_hi_W(S);
            } else {
                const HVX_VectorPair xw = Q6_W_vshuff_VVR(z, vld(x->Sk + (size_t)c * PS + px * 32), -1);
                s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), RR);
                s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre), RR);
            }
            HVX_Vector a = Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(Pp), s0), b = Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(Pp), s1);
            a = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(a, rnd), KV);
            b = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(b, rnd), KV);
            res[c] = Q6_Vub_vpack_VhVh_sat(b, a);
        }
        if (outrt) {
            for (int c = 0; c < nct; c++) vst(Y + c * PS + px * 32, res[c]);
        } else if (nct == 2) {
            const HVX_VectorPair P2 = Q6_W_vshuff_VVR(res[1], res[0], -32);
            uint8_t *d = Y + ((size_t)(y + 1) * (OW + 2) + xx + 1) * 64;
            vstu(d, Q6_V_lo_W(P2)); vstu(d + 128, Q6_V_hi_W(P2));
        } else {
            const HVX_VectorPair P2 = Q6_W_vshuff_VVR(res[1], res[0], -32), P3 = Q6_W_vshuff_VVR(res[3], res[2], -32);
            const HVX_VectorPair A = Q6_W_vshuff_VVR(Q6_V_lo_W(P3), Q6_V_lo_W(P2), -64), B = Q6_W_vshuff_VVR(Q6_V_hi_W(P3), Q6_V_hi_W(P2), -64);
            uint8_t *d = Y + ((size_t)(y + 1) * (OW + 2) + xx + 1) * 128;
            vst(d, Q6_V_lo_W(A)); vst(d + 128, Q6_V_hi_W(A)); vst(d + 256, Q6_V_lo_W(B)); vst(d + 384, Q6_V_hi_W(B));
        }
    }
}
static void frt_epi(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    frt_ctx *x = vc;
    const int R = x->op->ip[20], q = x->op->ip[21], RR = (R << 16) | (R & 0xffff), pre = 15 - q;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    const uint64_t tq = g_q8cur ? mbh_qt() : 0;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= x->nt) break;
        if (x->nct == 4) frt_tile(x, u, 4, RR, pre, rnd);
        else frt_tile(x, u, 2, RR, pre, rnd);
    }
    if (g_q8cur) __atomic_fetch_add(&g_q8cur[10], mbh_qt() - tq, __ATOMIC_RELAXED);
}

static int q8_conv_frt(const mbh_op *op, uint8_t *base)
{
    const int rtpre = g_rtnext == op, pfin = g_pfop == op;      /* handed over by the previous flat conv (Q8V_FNX) */
    const uint32_t pfo = g_pfofs;
    g_rtnext = NULL;
    const uint64_t tE = g_q8cur ? mbh_qt() : 0;
    const int mode = op->ip[1], OH = op->ip[10], OW = op->ip[11], N = op->ip[12], C = op->ip[4], CB = C >> 5, nct = N >> 5;
    const int P = op->N & 0xffff, phin = op->K & 255, phsk = (op->K >> 8) & 255, phi = (op->K >> 16) & 255, outrt = (op->M & 4) != 0;
    const int kt = op->ip[17], nbank = mode == 0 ? 1 : 2, NP = 3 * CB, m = P >> 6;
    if (!op->n0) return 0x70000011; if (mode >= 2 && !op->n1) return 0x70000012; if (!op->n2) return 0x70000013;
    if (kt != 9 * CB || (nct != 2 && nct != 4)) return 0x70000014;
    if ((P & 63) != 32 || phi != 32 || phin != phi || (mode >= 2 && phsk != phi) || P < OW + 2 || (OW & 3)) return 0x70000015;
    if (mode == 3 && !(op->M & 64)) return 0x70000016;           /* the int16 skip must be fused-downsample tiles */
    g_pfop = NULL;
    const uint8_t *X = q8a(base, op->in0, op->n0), *Sk = q8a(base, op->in1, op->n1);
    uint8_t *Y = q8a(base, op->out0, op->n2);
    const uint32_t PS = q8_fps(OH, P);
    /* Q8V_FNX: two weight slots of WR bytes (banks sized for 2), the rest of the layout at 2 WR, so consecutive flat convs
     * of one geometry share it: this conv prefetches the next one's weights into the other slot and, in its last HMX
     * step, issues the next one's block-0 phase buffer (it reads rows written by blocks 0, 1 here) into PA[0] / PB[0] */
    const int fnx = (g_q8v & Q8V_FNX) != 0;
    const uint32_t WR = al((uint32_t)nct * kt * WT8, 2048) + al((uint32_t)nct * 2 * BANK, 2048), wofs = fnx && pfin ? pfo : 0;
#define TS(oy_) ((((oy_) + 1) * P + phi) >> 6)
    const int tend = (OH * P + phi + OW + 63) >> 6;
    int R = (g_q8v >> 11 & 15) ? 4 * (int)(g_q8v >> 11 & 15) : 8;
    if (R & 1) R++;
    uint8_t *V = g_vtcm;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * nbank * BANK;
    uint8_t *Wv = V + wofs; uint32_t off = wofs + al(wb, 2048);
    uint8_t *Bv = V + off; off = al(off + bb, 2048);
    if (fnx) off = 2 * WR;
    /* row blocks: ramp 4, 6, 8, 12 (block b + 1's phase DMA, ~0.8 us / row, stays under block b's HMX, ~1.1 us / row),
     * then R, then an even block and the last one (short epilogue drain); every block but the last has an even row count */
    int bo[33], nblk = 0, Rmax = 0;
    {
        static const int up[4] = {4, 6, 8, 12};
        int y = 0;
        for (int i = 0; i < 4 && nblk < 30; i++) { const int a = up[i] < R ? up[i] : R; if (OH - y - a >= 8) { bo[nblk++] = y; y += a; } }
        while (OH - y > R + 8 && nblk < 30) { bo[nblk++] = y; y += R; }
        const int rem = OH - y;
        if (rem > 8) { bo[nblk++] = y; y += (rem - 6) & ~1; }
        bo[nblk++] = y; bo[nblk] = OH;
        for (int b = 0; b < nblk; b++) if (bo[b + 1] - bo[b] > Rmax) Rmax = bo[b + 1] - bo[b];
    }
    R = (Rmax + 1) & ~1;
    uint32_t otb, pa, pb;
    for (;;) {
        const int ntb = R * P / 64 + 1;
        otb = mode == 0 && !fnx ? 0 : (uint32_t)ntb * nct * 2 * TILE; pa = (uint32_t)ntb * NP * TILE; pb = (uint32_t)(ntb + 2 * m + 1) * NP * TILE;
        break;
    }
    if (off + 2 * (otb + pa + pb) > g_vtcm_size) return 0x70000017;
    uint8_t *otl[2] = {V + off, V + off + otb}; off += 2 * otb;
    uint8_t *PA[2] = {V + off, V + off + pa}; off += 2 * pa;
    uint8_t *PB[2] = {V + off, V + off + pb}; off += 2 * pb;
#define BT0(b_) TS(bo[b_])
#define BT1(b_) ((b_) == nblk - 1 ? tend : TS(bo[(b_) + 1]))
    int ld = -1, ldw = -1;
    if (fnx && pfin) { ldw = g_pfw[0]; ld = g_pfbk; }
    else { ldw = mbh_dma_1d(Wv, base + op->w, wb); ld = mbh_dma_1d(Bv, base + op->bank, bb); }
    int phd[2] = {-1, -1};
    const mbh_op *nxo = op + 1;
    if (nxo->kind == MBH_NONE) nxo++;
    const int nxf = fnx && nxo->kind == MBH_Q8 && nxo->ip[0] == 2 && (nxo->M & 1) && nxo->N == op->N && nxo->ip[4] == C && nxo->ip[12] == N &&
                    nxo->ip[17] == kt && nxo->ip[10] == OH && nxo->ip[11] == OW && (nxo->K >> 16 & 255) == phi;
    const int nxph = nxf && outrt && !(nblk & 1) && nblk >= 4 && nxo->n0 == op->n2;
#define FRT_PHASE(b_) do { \
        const int ta_ = BT0(b_), nt_ = BT1(b_) - ta_; \
        uint8_t *pa_ = PA[(b_) & 1], *pb_ = PB[(b_) & 1]; \
        for (int kw = 0; kw < 3; kw++) for (int cb = 0; cb < CB; cb++) { \
            mbh_dma_2d(pa_ + (size_t)(kw * CB + cb) * TILE, X + cb * PS + ((size_t)64 * ta_ + kw - 1) * 32, TILE, (uint32_t)nt_, \
                       (uint32_t)NP * TILE, TILE); \
            phd[(b_) & 1] = mbh_dma_2d(pb_ + (size_t)(kw * CB + cb) * TILE, X + cb * PS + ((size_t)64 * (ta_ - m - 1) + 32 + kw - 1) * 32, \
                                       TILE, (uint32_t)(nt_ + 2 * m + 1), (uint32_t)NP * TILE, TILE); \
        } \
    } while (0)
    if (fnx && rtpre) phd[0] = g_rtph;
    else FRT_PHASE(0);
    if (outrt) for (int c = 0; c < nct; c++) { zfill(Y + c * PS, (uint32_t)TS(0) * TILE); zfill(Y + c * PS + (size_t)tend * TILE, PS - (uint32_t)tend * TILE); }
    else q8_zero_border(Y, OH, OW, 1, N);
    mbh_dma_wait(ldw); mbh_dma_wait(ld);
    const uint32_t orng = 0x3Fu << 5, ar = (uint32_t)NP * TILE - 1, wrn = mbh_wt_range(NP * WT8);
    const int nw = mbh_nworkers();
    frt_ctx ex;
    memset(&ex, 0, sizeof ex);
    ex.op = op; ex.Sk = Sk; ex.Y = Y; ex.nct = nct; ex.mode = mode; ex.outrt = outrt; ex.OW = OW; ex.OH = OH; ex.P = P; ex.phi = phi; ex.PS = PS;
    ex.dsfl = (op->M & 512) != 0;
    uint64_t tA = g_q8cur ? mbh_qt() : 0;
    if (g_q8cur) { g_q8cur[1] += tA - tE; g_q8cur[7] = (uint64_t)nblk; }
    for (int b = 0; b <= nblk; b++) {
        int launched = 0;
        if (b < nblk) mbh_dma_wait(phd[b & 1]);
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[2] += t - tA; tA = t; }
        if (b + 1 < nblk) FRT_PHASE(b + 1);
        else if (b + 1 == nblk && nxph) {            /* the next conv's block 0 from our output (blocks 0, 1 are final) */
            const uint8_t *Xs = X;
            X = Y;
            FRT_PHASE(0);
            X = Xs;
            g_rtph = phd[0]; g_rtnext = nxo;
        }
        if (b + 1 == (nblk > 1 ? nblk : 0) && nxf) { /* the next conv's weights + banks into the other slot (after our last phase DMA) */
            const uint32_t nofs = wofs ? 0 : WR, nbb = (uint32_t)nct * (nxo->ip[1] == 0 ? 1 : 2) * BANK;
            g_pfw[0] = mbh_dma_1d(V + nofs, base + nxo->w, wb);
            g_pfbk = mbh_dma_1d(V + nofs + al(wb, 2048), base + nxo->bank, nbb);
            g_pfop = nxo; g_pfofs = nofs;
        }
        if (b > 0 && (mode >= 2 || outrt)) {
            ex.otl = otl[(b - 1) & 1]; ex.t0 = BT0(b - 1); ex.nt = BT1(b - 1) - ex.t0; atomic_init(&ex.next, 0);
            mbh_launch(frt_epi, &ex, nw); launched = 1;
        }
        if (b < nblk) {
            const int ta = BT0(b), tb = BT1(b);
            uint8_t *ot = otl[b & 1];
            const uint8_t *pha = PA[b & 1], *phb = PB[b & 1];
            UT_HOPEN(); for (int t = ta; t < tb; t++) {
                const int i = t - ta;
                const uint8_t *a0 = phb + (size_t)i * NP * TILE, *a1 = pha + (size_t)i * NP * TILE, *a2 = phb + (size_t)(i + 2 * m + 1) * NP * TILE;
                for (int c = 0; c < nct; c++) {
                    const uint8_t *wc = Wv + (size_t)c * kt * WT8;
                    __asm__ volatile("mxclracc\n" ::: "memory");
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a0), "r"(ar), "r"(wc), "r"(wrn) : "memory");
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a1), "r"(ar), "r"(wc + (size_t)NP * WT8), "r"(wrn) : "memory");
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a2), "r"(ar), "r"(wc + (size_t)2 * NP * WT8), "r"(wrn) : "memory");
                    const uint8_t *bk = Bv + (size_t)c * nbank * BANK;
                    if (mode == 0) {
                        mbh_bias_bank(bk);
                        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(Y + c * PS + (size_t)t * TILE), "r"(orng) : "memory");
                    } else {
                        uint8_t *o = ot + ((size_t)i * nct + c) * 2 * TILE;
                        mbh_bias_bank(bk);
                        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
                        mbh_bias_bank(bk + BANK);
                        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + TILE), "r"(orng) : "memory");
                    }
                }
            }
            MBH_SYNCHT();
        }
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[3] += t - tA; tA = t; }
        if (launched) mbh_join(frt_epi, &ex);
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[5] += t - tA; tA = t; }
    }
#undef FRT_PHASE
#undef BT0
#undef BT1
#undef TS
    mbh_dma_drain();
    if (g_q8cur) g_q8cur[6] += mbh_qt() - tA;
    return 0;
}

/* ---- Q8V_S2F (bit 27, round 4): the stride-2 3x3 conv of layer 2 (C = 64, flat output, fused downsample) reads its input
 * as four parity flat planes written by the layer-1 RT conv before it: plane (rp, cp, cb) pixel (i, j) = X[2 i + rp]
 * [2 j + cp][32 cb ..], at (i + 1) P + 32 + j (P, rows = the output's flat geometry). Tap (kh, kw) of output (oy, ox)
 * is plane (kh != 1, kw != 1) at (oy - (kh == 0), ox - (kw == 0)): a flat shift of -P (kh = 0) and -1 (kw = 0), so the
 * im2col of a block is 9 x CB VTCM->VTCM 2D UDMA descriptors into [tile][kh][kw][cb] and one 18-tile :deep per output
 * tile; the downsample is its centre tap (tiles 8, 9), written in place as flat HMX tiles. No HVX pack or assemble. */
static void rt_epi_s2(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    rt_ctx *x = vc;
    const mbh_op *op = x->op;
    const int R = op->ip[20], q = op->ip[21], Tpr = x->Tpr;
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q, so = (x->phsk - x->phout) * 32;
    const uint32_t RS = (uint32_t)Tpr * TILE, PS = x->PS, P2 = (uint32_t)x->s2P, PS2 = x->s2PS;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1)), z = Q6_V_vzero();
    const int nu = x->rows * Tpr, oy0 = x->oy0, OW = x->OW;
    const uint8_t *otl = x->otl, *Sk = x->Sk;
    uint8_t *S = x->Y;
    const int A = !(so & 127) && !((uintptr_t)Sk & 127);
    const uint64_t tq = g_q8cur ? mbh_qt() : 0;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= nu) break;
        const int r = u / Tpr, j = u - r * Tpr, oy = oy0 + r, rp = oy & 1, ii = oy >> 1;
        const uint8_t *tj = otl + (size_t)(r * Tpr + j) * 2 * 2 * TILE;
        const uint8_t *s0p = Sk + (size_t)(oy + 1) * RS + j * TILE + so, *s1p = s0p + PS;
        uint8_t *d00 = S + (size_t)((rp * 2 + 0) * 2 + 0) * PS2 + ((size_t)(ii + 1) * P2 + 32) * 32;
        uint8_t *d01 = d00 + PS2, *d10 = d00 + 2 * PS2, *d11 = d00 + 3 * PS2;   /* (cp, cb) = (0, 1), (1, 0), (1, 1) */
        for (int p = 0; p < 8; p++) {
            const int x0 = 64 * j + 8 * p, jj = x0 >> 1;
            if (x0 >= OW) { vst(d00 + jj * 32, z); vst(d01 + jj * 32, z); vst(d10 + jj * 32, z); vst(d11 + jj * 32, z); continue; }
            HVX_Vector e[2][2];                                   /* [vector a / b][cb] */
            for (int k = 0; k < 2; k++) {
                const int v = 2 * p + 1 + k;
                const uint8_t *t0 = v < 16 ? tj + v * 128 : tj + 2 * 2 * TILE, *t1 = t0 + 2 * TILE;
                const HVX_VectorPair P0 = Q6_W_vshuff_VVR(vld(t0 + TILE), vld(t0), -1), P1 = Q6_W_vshuff_VVR(vld(t1 + TILE), vld(t1), -1);
                const HVX_VectorPair X0 = Q6_W_vshuff_VVR(z, A ? vld(s0p + v * 128) : vldu(s0p + v * 128), -1);
                const HVX_VectorPair X1 = Q6_W_vshuff_VVR(z, A ? vld(s1p + v * 128) : vldu(s1p + v * 128), -1);
                const HVX_Vector a0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X0), pre), RR);
                const HVX_Vector a1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X0), pre), RR);
                const HVX_Vector b0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_lo_W(X1), pre), RR);
                const HVX_Vector b1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(X1), pre), RR);
                HVX_Vector c0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P0), a0), rnd), KV);
                HVX_Vector c1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P0), a1), rnd), KV);
                HVX_Vector f0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(P1), b0), rnd), KV);
                HVX_Vector f1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(P1), b1), rnd), KV);
                e[k][0] = Q6_Vub_vpack_VhVh_sat(c1, c0);
                e[k][1] = Q6_Vub_vpack_VhVh_sat(f1, f0);
            }
            const HVX_VectorPair D0 = Q6_W_vdeal_VVR(e[1][0], e[0][0], -32), D1 = Q6_W_vdeal_VVR(e[1][1], e[0][1], -32);
            vst(d00 + jj * 32, Q6_V_lo_W(D0)); vst(d10 + jj * 32, Q6_V_hi_W(D0));
            vst(d01 + jj * 32, Q6_V_lo_W(D1)); vst(d11 + jj * 32, Q6_V_hi_W(D1));
        }
    }
    if (g_q8cur) __atomic_fetch_add(&g_q8cur[10], mbh_qt() - tq, __ATOMIC_RELAXED);
}

static int q8_conv_s2f(const mbh_op *op, uint8_t *base)
{
    g_rtnext = NULL; g_pfop = NULL;
    const uint64_t tE = g_q8cur ? mbh_qt() : 0;
    const int mode = op->ip[1], C = op->ip[4], CB = C >> 5, OH = op->ip[10], OW = op->ip[11], N = op->ip[12], nct = N >> 5;
    const int kt = op->ip[17], dsk = op->nout, P = op->N & 0xffff, phi = (op->K >> 16) & 255, m = P >> 6;
    (void)m;
    if (mode || op->ip[6] != 3 || op->ip[7] != 3 || op->ip[8] != 2 || kt != 9 * CB || 9 * CB > 32 || (nct != 2 && nct != 4)) return 0x70000031;
    if (!(op->N & 0x10000) || (P & 63) != 32 || phi != 32 || P < OW + 2 || !op->n0 || !op->n2 || (OW & 3)) return 0x70000032;
    if (dsk && (dsk != CB || !(op->M & 32))) return 0x70000033;
    const uint8_t *X = q8a(base, op->in0, op->n0);
    uint8_t *Y = q8a(base, op->out0, op->n2), *dsY = dsk ? g_q8top - op->kt : NULL;
    const uint32_t PS = q8_fps(OH, P);
#define TS(oy_) ((((oy_) + 1) * P + phi) >> 6)
    const int tend = (OH * P + phi + OW + 63) >> 6;
    int R = (g_q8v >> 11 & 15) ? 4 * (int)(g_q8v >> 11 & 15) : 8;
    if (R & 1) R++;
    int bo[33], nblk = 0, Rmax = 0;
    {
        static const int up[4] = {4, 6, 8, 12};
        int y = 0;
        for (int i = 0; i < 4 && nblk < 30; i++) { const int a = up[i] < R ? up[i] : R; if (OH - y - a >= 8) { bo[nblk++] = y; y += a; } }
        while (OH - y > R + 8 && nblk < 30) { bo[nblk++] = y; y += R; }
        const int rem = OH - y;
        if (rem > 8) { bo[nblk++] = y; y += (rem - 6) & ~1; }
        bo[nblk++] = y; bo[nblk] = OH;
        for (int b = 0; b < nblk; b++) if (bo[b + 1] - bo[b] > Rmax) Rmax = bo[b + 1] - bo[b];
    }
    const int ntb = ((Rmax + 1) & ~1) * P / 64 + 1, KT = 9 * CB;
    uint8_t *V = g_vtcm;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * BANK, dwb = (uint32_t)nct * dsk * WT8, dbb = (uint32_t)nct * 2 * BANK;
    uint32_t off = 0;
    uint8_t *Wv = V + off; off = al(off + wb, 2048);
    uint8_t *Bv = V + off; off = al(off + bb, 2048);
    uint8_t *dW = V + off; off = al(off + dwb, 2048);
    uint8_t *dB = V + off; off = al(off + dbb, 2048);
    const uint32_t phb = (uint32_t)ntb * KT * TILE;
    uint8_t *PH[2] = {V + off, V + off + phb}; off += 2 * phb;
    if (off > g_vtcm_size) return 0x70000034;
#define BT0(b_) TS(bo[b_])
#define BT1(b_) ((b_) == nblk - 1 ? tend : TS(bo[(b_) + 1]))
    int ld = mbh_dma_1d(Wv, base + op->w, wb);
    ld = mbh_dma_1d(Bv, base + op->bank, bb);
    if (dsk) { ld = mbh_dma_1d(dW, base + op->in2, dwb); ld = mbh_dma_1d(dB, base + op->cs, dbb); }
    int phd[2] = {-1, -1};
#define S2_PHASE(b_) do { \
        const int ta_ = BT0(b_), nt_ = BT1(b_) - ta_; \
        uint8_t *ph_ = PH[(b_) & 1]; \
        for (int kh = 0; kh < 3; kh++) for (int kw = 0; kw < 3; kw++) for (int cb = 0; cb < CB; cb++) { \
            const int rp_ = kh != 1, cp_ = kw != 1, d_ = (kh == 0 ? -P : 0) + (kw == 0 ? -1 : 0); \
            phd[(b_) & 1] = mbh_dma_2d(ph_ + (size_t)((kh * 3 + kw) * CB + cb) * TILE, \
                                       X + (size_t)((rp_ * 2 + cp_) * CB + cb) * PS + ((size_t)64 * ta_ + d_) * 32, TILE, (uint32_t)nt_, \
                                       (uint32_t)KT * TILE, TILE); \
        } \
    } while (0)
    S2_PHASE(0);
    for (int c = 0; c < nct; c++) { zfill(Y + c * PS, (uint32_t)TS(0) * TILE); zfill(Y + c * PS + (size_t)tend * TILE, PS - (uint32_t)tend * TILE); }
    mbh_dma_wait(ld);
    const uint32_t orng = 0x3Fu << 5, ar = (uint32_t)KT * TILE - 1, wrn = mbh_wt_range(KT * WT8), ard = (uint32_t)dsk * TILE - 1, wrd = mbh_wt_range(dsk * WT8);
    const int nw = mbh_nworkers();
    frt_ctx ex;
    memset(&ex, 0, sizeof ex);
    ex.op = op; ex.Y = Y; ex.nct = nct; ex.mode = 0; ex.outrt = 1; ex.OW = OW; ex.OH = OH; ex.P = P; ex.phi = phi; ex.PS = PS;
    uint64_t tA = g_q8cur ? mbh_qt() : 0;
    if (g_q8cur) { g_q8cur[1] += tA - tE; g_q8cur[7] = (uint64_t)nblk; }
    for (int b = 0; b <= nblk; b++) {
        int launched = 0;
        if (b < nblk) mbh_dma_wait(phd[b & 1]);
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[2] += t - tA; tA = t; }
        if (b + 1 < nblk) S2_PHASE(b + 1);
        if (b > 0) { ex.t0 = BT0(b - 1); ex.nt = BT1(b - 1) - ex.t0; atomic_init(&ex.next, 0); mbh_launch(frt_epi, &ex, nw); launched = 1; }
        if (b < nblk) {
            const int ta = BT0(b), tb = BT1(b);
            const uint8_t *ph = PH[b & 1];
            UT_HOPEN(); for (int t = ta; t < tb; t++) {
                const uint8_t *a = ph + (size_t)(t - ta) * KT * TILE;
                for (int c = 0; c < nct; c++) {
                    __asm__ volatile("mxclracc\n" ::: "memory");
                    __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a), "r"(ar), "r"(Wv + (size_t)c * kt * WT8), "r"(wrn) : "memory");
                    mbh_bias_bank(Bv + (size_t)c * BANK);
                    __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                    __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(Y + c * PS + (size_t)t * TILE), "r"(orng) : "memory");
                }
                if (dsk)
                    for (int c = 0; c < nct; c++) {
                        uint8_t *o = dsY + ((size_t)t * nct + c) * 2 * TILE;
                        __asm__ volatile("mxclracc\n" ::: "memory");
                        __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(a + (size_t)4 * CB * TILE), "r"(ard), "r"(dW + (size_t)c * dsk * WT8), "r"(wrd) : "memory");
                        mbh_bias_bank(dB + (size_t)c * 2 * BANK);
                        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
                        mbh_bias_bank(dB + (size_t)c * 2 * BANK + BANK);
                        __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                        __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + TILE), "r"(orng) : "memory");
                    }
            }
            MBH_SYNCHT();
        }
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[3] += t - tA; tA = t; }
        if (launched) mbh_join(frt_epi, &ex);
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[5] += t - tA; tA = t; }
    }
#undef S2_PHASE
#undef BT0
#undef BT1
#undef TS
    mbh_dma_drain();
    if (g_q8cur) g_q8cur[6] += mbh_qt() - tA;
    return 0;
}

static int q8_conv_rt(const mbh_op *op, uint8_t *base)
{
    if (op->N & 0x10000) return q8_conv_frt(op, base);          /* Q8V_FRT flat planes */
    const int rtpre = g_rtnext == op;
    g_rtnext = NULL;
    const uint64_t tE = g_q8cur ? mbh_qt() : 0;
    const int mode = op->ip[1], OH = op->ip[10], OW = op->ip[11], N = op->ip[12], C = op->ip[4], CB = C >> 5, nct = N >> 5;
    const int Tpr = op->N, phin = op->K & 255, phsk = (op->K >> 8) & 255, phout = (op->K >> 16) & 255, outrt = (op->M & 4) != 0;
    const int kt = op->ip[17], nbank = mode == 0 ? 1 : 2, NP = 3 * CB;
    if (!op->n0) return 0x70000001; if (mode == 2 && !op->n1) return 0x70000002; if (!op->n2) return 0x70000003;
    if (kt != 9 * CB || (nct != 2 && nct != 4)) return 0x70000004; if (phin != phout || (mode >= 2 && phsk != phout)) return 0x70000005;
    g_pfop = NULL;
    const uint8_t *X = q8a(base, op->in0, op->n0), *Sk = q8a(base, op->in1, op->n1);
    uint8_t *Y = q8a(base, op->out0, op->n2);
    const uint32_t RS = (uint32_t)Tpr * TILE, PS = (uint32_t)(OH + 2) * RS;
    const int R = (g_q8v >> 11 & 15) ? 4 * (int)(g_q8v >> 11 & 15) : 8;   /* Q8V bits 11-14: rows / 4 */
    const uint16_t *BO, *BR;
    const int nblk = q8_blocks(op, (g_q8v & Q8V_RAMPRT) != 0, OH, OW, Tpr, R, &BO, &BR);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * nbank * BANK;
    uint8_t *Wv = V + off; off = al(off + wb, 2048);
    uint8_t *Bv = V + off; off = al(off + bb, 2048);
    const uint32_t otb = (uint32_t)R * Tpr * nct * 2 * TILE, phb = (uint32_t)(R + 2) * Tpr * NP * TILE;
    uint8_t *otl[2] = {V + off, V + off + otb};
    off += 2 * otb;
    uint8_t *PH[2] = {V + off, V + off + phb};
    off += 2 * phb;
    if (off > g_vtcm_size) return 0x70000007;
    int ld = mbh_dma_1d(Wv, base + op->w, wb);
    ld = mbh_dma_1d(Bv, base + op->bank, bb);
    /* phase buffer of block b: PH[yy][j][kw][cb] = input plane cb, padded row oy0 + yy, columns 64 j + kw - 1 .. (the
     * window is contiguous in the [cb][rows][tiles] plane: one 2D descriptor per (kw, cb) for the whole block) */
    int phd[2] = {-1, -1};
#define RT_PHASE(bb_) do { \
        const int oy0_ = BO[bb_], rows_ = BR[bb_] + 2; \
        uint8_t *ph_ = PH[(bb_) & 1]; \
        for (int kw = 0; kw < 3; kw++) for (int cb = 0; cb < CB; cb++) \
            phd[(bb_) & 1] = mbh_dma_2d(ph_ + (size_t)(kw * CB + cb) * TILE, X + cb * PS + (size_t)oy0_ * RS + (kw - 1) * 32, TILE, \
                                        (uint32_t)(rows_ * Tpr), (uint32_t)NP * TILE, TILE); \
    } while (0)
    if (rtpre) phd[0] = g_rtph;
    else RT_PHASE(0);
    /* Q8V_RTNX: the next op is an RT conv of the same geometry reading this conv's output: its block-0 phase buffer
     * (input rows 0 .. R + 1, written by blocks 0, 1 here) goes into PH[0] (free in the last HMX step when nblk is even;
     * identical VTCM layout) */
    const mbh_op *nxo = op + 1;
    if (nxo->kind == MBH_NONE) nxo++;
    const int rtnx = (g_q8v & Q8V_RTNX) && !(g_q8v & Q8V_RAMPRT) && nblk >= 4 && !(nblk & 1) && R < OH && nxo->kind == MBH_Q8 && nxo->ip[0] == 2 &&
                     (nxo->M & 1) && nxo->N == Tpr && nxo->ip[10] == OH && nxo->ip[11] == OW && nxo->ip[4] == C && nxo->ip[12] == N &&
                     nxo->ip[17] == kt && op->n2 && nxo->n0 == op->n2 && (nxo->K & 255) == phout && (op->M & 4);
    const int s2o = (op->M & 128) != 0;                          /* Q8V_S2F: write parity flat planes */
    const int s2P = (OW / 2 + 2 + 31) / 32 * 32;
    const uint32_t s2PS = q8_fps(OH / 2, s2P);
    if (s2o && (mode != 2 || nct != 2 || outrt || phout != 4 || (s2P & 63) != 32 || (OH & 1) || (OW & 7) || !(g_q8v & Q8V_EPI))) return 0x70000035;
    if (s2o) for (int pl = 0; pl < 4 * nct; pl++) {
        const uint32_t h0 = (uint32_t)(((s2P + 32) >> 6)) * TILE, t0 = (uint32_t)((OH / 2 + 1) * s2P + 32) * 32;
        zfill(Y + pl * s2PS, h0); zfill(Y + pl * s2PS + t0, s2PS - t0);
    }
    else if (outrt) for (int cb = 0; cb < nct; cb++) { zfill(Y + cb * PS, RS); zfill(Y + cb * PS + (size_t)(OH + 1) * RS, RS); }
    else q8_zero_border(Y, OH, OW, 1, N);
    const int cL = phout - 1, cR = OW + phout;
    const HVX_Vector mL = rt_keepmask(cL), mR = rt_keepmask(cR);
    mbh_dma_wait(ld);
    const uint32_t orng = 0x3Fu << 5, ar = (uint32_t)NP * TILE - 1, wrn = mbh_wt_range(NP * WT8);
    const int nw = mbh_nworkers();
    rt_ctx ex;
    memset(&ex, 0, sizeof ex);
    ex.op = op; ex.Sk = Sk; ex.Y = Y; ex.Tpr = Tpr; ex.nct = nct; ex.outrt = outrt; ex.OW = OW; ex.phout = phout; ex.phsk = phsk;
    ex.PS = PS; ex.mL = mL; ex.mR = mR; ex.vL = cL / 4; ex.vR = cR / 4; ex.mode = mode; ex.RSk = 2 * RS; ex.PSk = 2 * PS;
    mbh_task_fn epi = s2o ? rt_epi_s2 : (g_q8v & Q8V_EPI) && mode == 2 && nct == 2 ? rt_epi2 : rt_epi;
    ex.s2P = s2P; ex.s2PS = s2PS;
    rtz_ctx zx;
    memset(&zx, 0, sizeof zx);
    zx.Y = Y; zx.PS = PS; zx.RS = (int)RS; zx.CB = nct; zx.vL = cL / 4; zx.vR = cR / 4; zx.mL = mL; zx.mR = mR;
    uint64_t tA = g_q8cur ? mbh_qt() : 0;
    if (g_q8cur) { g_q8cur[1] += tA - tE; g_q8cur[7] = (uint64_t)nblk; }
    for (int b = 0; b <= nblk; b++) {
        const int pb = b - 1, prow0 = pb >= 0 ? BO[pb] : 0, prows = pb >= 0 ? BR[pb] : 0;
        int launched = 0;
        if (b < nblk) mbh_dma_wait(phd[b & 1]);
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[2] += t - tA; tA = t; }
        if (b + 1 < nblk) RT_PHASE(b + 1);
        else if (b + 1 == nblk && rtnx) {
            const uint8_t *Xn = g_q8top - nxo->n0;
            for (int kw = 0; kw < 3; kw++) for (int cb = 0; cb < CB; cb++)
                g_rtph = mbh_dma_2d(PH[0] + (size_t)(kw * CB + cb) * TILE, Xn + cb * PS + (size_t)(kw - 1) * 32, TILE,
                                    (uint32_t)((R + 2) * Tpr), (uint32_t)NP * TILE, TILE);
            g_rtnext = nxo;
        }
        if (prows > 0) {
            if (mode >= 2) { ex.otl = otl[pb & 1]; ex.oy0 = prow0; ex.rows = prows; atomic_init(&ex.next, 0); mbh_launch(epi, &ex, nw); }
            else if (g_q8v & Q8V_RTX0) { zx.rows0 = prow0; zx.rows = prows; atomic_init(&zx.next, 0); rt_padcols(&zx, 0, 1); launched = -1; }
            else { zx.rows0 = prow0; zx.rows = prows; atomic_init(&zx.next, 0); mbh_launch(rt_padcols, &zx, nw); }
            if (!launched) launched = 1;
        }
        if (b < nblk) {
            const int oy0 = BO[b], rows = BR[b];
            uint8_t *ot = otl[b & 1];
            const uint8_t *ph = PH[b & 1]; UT_HOPEN();
            for (int r = 0; r < rows; r++) {
                const int oy = oy0 + r;
                for (int j = 0; j < Tpr; j++)
                    for (int c = 0; c < nct; c++) {
                        __asm__ volatile("mxclracc\n" ::: "memory");
                        const uint8_t *wc = Wv + (size_t)c * kt * WT8;
                        for (int kh = 0; kh < 3; kh++)
                            __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %3)\n}\n"
                                             ::"r"(ph + (size_t)((r + kh) * Tpr + j) * NP * TILE), "r"(ar), "r"(wc + (size_t)kh * NP * WT8), "r"(wrn) : "memory");
                        const uint8_t *bk = Bv + (size_t)c * nbank * BANK;
                        if (mode == 0) {
                            mbh_bias_bank(bk);
                            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_SAT) : "memory");
                            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(Y + c * PS + (size_t)(oy + 1) * RS + j * TILE), "r"(orng) : "memory");
                        } else {
                            uint8_t *o = ot + ((size_t)(r * Tpr + j) * nct + c) * 2 * TILE;
                            mbh_bias_bank(bk);
                            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAPK) : "memory");
                            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o), "r"(orng) : "memory");
                            mbh_bias_bank(bk + BANK);
                            __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(CT_WRAP) : "memory");
                            __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + TILE), "r"(orng) : "memory");
                        }
                    }
            }
            MBH_SYNCHT();
        }
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[3] += t - tA; tA = t; }
        if (launched > 0) {
            if (mode >= 2) mbh_join(epi, &ex);
            else mbh_join(rt_padcols, &zx);
        }
        if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[5] += t - tA; tA = t; }
    }
#undef RT_PHASE
    mbh_dma_drain();
    if (g_q8cur) g_q8cur[6] += mbh_qt() - tA;
    return 0;
}


/* ---- stem with the fused maxpool read straight from the HMX output tiles (option bit 7, RT stem) ----
 * Stem tiles of block b (R = 8 stem rows): otl[b & 1][row][5 tiles][2 ct][64 x 32] (hmx_run_st order). Step b: HMX(b);
 * workers pack(b + 1), pool(b - 1) (pooled rows of block b - 1 from its tiles + the last stem row of block b - 2, saved
 * in prv[(b - 2) & 1]) into the RT planes, and save block b - 1's last stem row. Same max arithmetic as pool_unit. */
typedef struct {
    const mbh_op *op;
    cv_blk pk;
    int npk, upr, gpr;
    const uint8_t *ot, *prev;          /* pool: tiles of the block, last stem row of the block before (NULL: top) */
    uint8_t *prvdst;                   /* copy of the block's last stem row */
    int npool, lastrow, p0;
    uint8_t *Y;
    uint32_t PS, RS;
    int phi, POW, st2;
    atomic_int next;
} stp_ctx;

static inline HVX_Vector st_vmax(const stp_ctx *x, int pr, int c, int k)
{
    const int tpr = 5, nct = 2;
    const size_t o = ((size_t)(k >> 4) * nct + c) * TILE + (k & 15) * 128;
    const uint8_t *r1 = x->ot + (size_t)(2 * pr) * tpr * nct * TILE, *r2 = r1 + (size_t)tpr * nct * TILE;
    HVX_Vector v = Q6_Vub_vmax_VubVub(vld(r1 + o), vld(r2 + o));
    const uint8_t *r0 = pr > 0 ? r1 - (size_t)tpr * nct * TILE : x->prev;
    if (r0) v = Q6_Vub_vmax_VubVub(v, vld(r0 + o));
    return v;
}

static void stp_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    stp_ctx *x = vc;
    const mbh_op *op = x->op;
    const int ncopy = x->prvdst ? 10 : 0, tot = x->npk + 2 * x->npool + ncopy;
    uint64_t tu[3] = {0, 0, 0};
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= tot) break;
        const uint64_t tq = g_q8cur ? mbh_qt() : 0;
        const int ty = u < x->npk ? 0 : u < x->npk + 2 * x->npool ? 2 : 1;
        if (u < x->npk) {
            const int r = u / x->upr, c = u - r * x->upr;
            if (x->st2) stem_unit2(&x->pk, op->ip[3] + 6, r, c * 16, x->gpr);
            else stem_unit(op, &x->pk, r, c * 16, x->gpr);
        } else if (u < x->npk + 2 * x->npool) {
            const int q = u - x->npk, pr = q >> 1, c = q & 1;
            uint8_t *row = x->Y + c * x->PS + (size_t)(x->p0 + pr + 1) * x->RS;
            if ((g_q8v & Q8V_POOLF) && x->POW == 160) {
                /* the same maxima with hoisted row pointers: tile t of a stem row holds k = 16 t .. 16 t + 15 (5 tiles,
                 * 2 column tiles); no previous row = max with row 2 pr again (max(a, b, a) = max(a, b)) */
                const size_t rsb = (size_t)5 * 2 * TILE;
                const uint8_t *r1 = x->ot + (size_t)(2 * pr) * rsb + (size_t)c * TILE, *r2 = r1 + rsb;
                const uint8_t *r0 = pr > 0 ? r1 - rsb : x->prev ? x->prev + (size_t)c * TILE : r1;
                const int phi = x->phi;
                HVX_Vector pv = Q6_V_vzero();
                for (int t = 0; t < 5; t++) {
                    const size_t ot = (size_t)t * 2 * TILE;
                    for (int i = 0; i < 8; i++) {
                        const size_t o = ot + (size_t)i * 256;
                        const HVX_Vector a = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vld(r1 + o), vld(r2 + o)), vld(r0 + o));
                        const HVX_Vector b = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vld(r1 + o + 128), vld(r2 + o + 128)), vld(r0 + o + 128));
                        HVX_VectorPair D = Q6_W_vdeal_VVR(b, a, -32);
                        const HVX_Vector ev = Q6_V_lo_W(D), od = Q6_V_hi_W(D);
                        const HVX_Vector sh = Q6_V_vlalign_VVR(od, pv, 32);
                        vst(row + (size_t)(4 * (8 * t + i) + phi) * 32, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(ev, od), sh));
                        pv = od;
                    }
                }
                vst(row + (size_t)(phi - 4) * 32, Q6_V_vzero());
                vst(row + (size_t)(160 + phi) * 32, Q6_V_vzero());
                if (g_q8cur) tu[ty] += mbh_qt() - tq;
                continue;
            }
            HVX_Vector ph = Q6_V_vzero();
            for (int uu = 0; uu < x->POW / 4; uu++) {
                const HVX_Vector a = st_vmax(x, pr, c, 2 * uu), b = st_vmax(x, pr, c, 2 * uu + 1);
                HVX_VectorPair D = Q6_W_vdeal_VVR(b, a, -32);
                const HVX_Vector ev = Q6_V_lo_W(D), od = Q6_V_hi_W(D);
                const HVX_Vector sh = Q6_V_vlalign_VVR(od, ph, 32);           /* pixel 2q - 1 */
                vst(row + (size_t)(4 * uu + x->phi) * 32, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(ev, od), sh));
                ph = od;
            }
            vst(row + (size_t)(x->phi - 4) * 32, Q6_V_vzero());
            vst(row + (size_t)(x->POW + x->phi) * 32, Q6_V_vzero());
        } else {
            const int t = u - x->npk - 2 * x->npool;                          /* tile (t / 2, ct t % 2) of the last row */
            const uint8_t *s0 = x->ot + ((size_t)x->lastrow * 5 * 2 + t) * TILE;
            uint8_t *d0 = x->prvdst + (size_t)t * TILE;
            for (int i = 0; i < 16; i++) vst(d0 + i * 128, vld(s0 + i * 128));
        }
        if (g_q8cur) tu[ty] += mbh_qt() - tq;
    }
    if (g_q8cur) for (int i = 0; i < 3; i++) if (tu[i]) __atomic_fetch_add(&g_q8cur[9 + i], tu[i], __ATOMIC_RELAXED);
}

static int q8_stem_rt(const mbh_op *op, uint8_t *base)
{
    const uint64_t tE = g_q8cur ? mbh_qt() : 0;
    const int IW = op->ip[3], C = op->ip[4], OH = op->ip[10], OW = op->ip[11], N = op->ip[12], kt = op->ip[17];
    const int nct = N >> 5, phi = (op->K >> 16) & 255, Tpr = op->N, R = (g_q8v >> 15 & 15) ? 4 * (int)(g_q8v >> 15 & 15) : 8, rowb = (IW + 6) * C, gpr = OW >> 2, POW = OW / 2;
    if (!op->n0 || !op->n2 || nct != 2 || kt != 7 || (OW & 63) || OW / 64 != 5 || (OH % 2) || (phi & 3) || phi < 4 || Tpr * 64 < POW + phi + 4)
        return 0x70000008;
    g_pfop = NULL;
    const uint8_t *X = q8a(base, op->in0, op->n0);
    uint8_t *Y = q8a(base, op->out0, op->n2);
    const uint32_t RS = (uint32_t)Tpr * TILE, PS = (uint32_t)(OH / 2 + 2) * RS;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * BANK;
    uint8_t *Wv = V + off; off = al(off + wb, 2048);
    uint8_t *Bv = V + off; off = al(off + bb, 2048);
    const int nrowm = (R - 1) * 2 + 7, nrt = R * OW / 64;
    g_ststr = (g_q8v & Q8V_STD) && C == 4 && !(OW & 63) ? nrowm : 0;
    const uint32_t abuf = (uint32_t)nrowm * (OW >> 2) * 128 + 8192, otb = (uint32_t)nrt * nct * TILE, prb = 5u * nct * TILE;
    uint8_t *tiles[2], *otl[2], *prv[2];
    for (int i = 0; i < 2; i++) { tiles[i] = V + off; off = al(off + abuf, 2048); }
    for (int i = 0; i < 2; i++) { otl[i] = V + off; off = al(off + otb, 2048); }
    for (int i = 0; i < 2; i++) { prv[i] = V + off; off = al(off + prb, 2048); }
    if (off > g_vtcm_size) return 0x70000009;
    int ld = mbh_dma_1d(Wv, base + op->w, wb);
    ld = mbh_dma_1d(Bv, base + op->bank, bb);
    for (int cb = 0; cb < 2; cb++) { zfill(Y + cb * PS, RS); zfill(Y + cb * PS + (size_t)(OH / 2 + 1) * RS, RS); }
    const int nblk = (OH + R - 1) / R, nw = mbh_nworkers();
#define SRB(b) (OH - (b) * R < R ? OH - (b) * R : R)
    stp_ctx x;
    memset(&x, 0, sizeof x);
    x.op = op; x.upr = gpr >> 4; x.gpr = gpr; x.Y = Y; x.PS = PS; x.RS = RS; x.phi = phi; x.POW = POW;
    x.st2 = (g_q8v & Q8V_ST2) && C == 1;
#define SNPK(rb) ((x.st2 ? (rb) + 2 : ((rb) - 1) * 2 + 7) * x.upr)
    /* pack block 0 alone */
    x.pk = (cv_blk){.slab = X, .y0 = 0, .tiles = tiles[0], .oy0 = 0, .Rb = SRB(0), .rows = SRB(0) * OW};
    x.npk = SNPK(SRB(0));
    atomic_init(&x.next, 0);
    mbh_parallel(stp_task, &x, nw);
    mbh_dma_wait(ld);
    uint64_t tA = g_q8cur ? mbh_qt() : 0;
    if (g_q8cur) { g_q8cur[1] += tA - tE; g_q8cur[7] = (uint64_t)nblk; }
    for (int b = 0; b <= nblk; b++) {
        x.npk = 0; x.npool = 0; x.prvdst = NULL;
        if (b + 1 < nblk) {
            const int oy0 = (b + 1) * R;
            x.pk = (cv_blk){.slab = X + (size_t)(2 * oy0) * rowb, .y0 = 2 * oy0, .tiles = tiles[(b + 1) & 1], .oy0 = oy0, .Rb = SRB(b + 1), .rows = SRB(b + 1) * OW};
            x.npk = SNPK(SRB(b + 1));
        }
        if (b >= 1) {
            const int b1 = b - 1;
            x.ot = otl[b1 & 1];
            x.prev = b1 >= 1 ? prv[(b1 - 1) & 1] : NULL;
            x.npool = SRB(b1) / 2;
            x.p0 = b1 * R / 2;
            x.lastrow = SRB(b1) - 1;
            x.prvdst = prv[b1 & 1];
        }
        atomic_init(&x.next, 0);
        if (b < nblk) {
            mbh_launch(stp_task, &x, nw);
            if (x.st2) hmx_run_st2(tiles[b & 1], Wv, Bv, otl[b & 1], (SRB(b) * OW + 63) >> 6, nct, OW >> 2);
            else hmx_run_st(tiles[b & 1], Wv, Bv, otl[b & 1], (SRB(b) * OW + 63) >> 6, nct, OW >> 2);
            if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[3] += t - tA; tA = t; }
            mbh_join(stp_task, &x);
            if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[5] += t - tA; tA = t; }
        } else {
            mbh_parallel(stp_task, &x, nw);
            if (g_q8cur) { const uint64_t t = mbh_qt(); g_q8cur[6] += t - tA; tA = t; }
        }
    }
#undef SRB
#undef SNPK
    mbh_dma_drain();
    g_ststr = 0;
    return 0;
}

/* ---- generic conv VTCM plan (round 5): a pure function of the op, its next table entry, the previous conv's weight
 * prefetch (pfin, wofs) and g_vtcm_size / g_q8top / g_q8x / g_q8v. Q8V_PLC caches it per op table slot (key = those
 * inputs, the op and next entry compared by content). Q8V_XPK plans the next conv with the same function, so both
 * convs agree on where the next conv's buffers live (the shared VTCM plan of a conv pair). */
typedef struct q8cp_s {
    const mbh_op *kp, *nx;              /* key (first line): op, next entry, host table generation (fp[6]), runtime */
    const uint8_t *ktop;
    uint32_t knonce, kvs, kx, kv, kwofs;
    int kpfin, rc;
    int ph, st32, fast, dsk, direct, skdir, ydir, fpool, pfclean, pfnext;
    int R, nblk, nrtm, nrowm, PL, Wgp, tpr, nnct, nkt;
    uint32_t wofs, nofs, nsz, nwb, nbb, wb, bb, abufm, dswb, dsbb;
    uint8_t *Wv, *Bv, *dsW, *dsB, *stage, *slab[3], *tiles[2], *otl[2], *ost[2], *ost3, *pst[2], *vmx, *dsot[2], *skv[4], *ost8[2];
    /* Q8V_XPK decision (q8_xplan, once per plan): consumer B, its plan, the slot, rows [0, xrH) in the last HMX step */
    int xdone, xrH, xR0, xupr, xpfin;
    const mbh_op *xb;
    const struct q8cp_s *xp;
    uint8_t *xs;
    uint32_t xwofs, xvs;
    mbh_op kop, knx;                    /* key when the host wrote no table generation: content compare */
    uint16_t bo[64], br[64];
} q8cp;
static q8cp g_cp[64];
static uint32_t g_q8seq;                /* mbh_q8 calls (Q8V_XPK: the consumer must be the very next call) */
#define Q8V_XPK (1u << 29)              /* generic convs: the next generic conv's block-0 im2col is packed by this conv's workers */
#define Q8V_PLC (1u << 30)              /* generic convs: VTCM plans cached per op (key: host table generation in fp[6]) */
#define Q8V_L2P (1u << 31)              /* every q8 op: L2 prefetch of the next table entries and their plan-cache slots */
static inline const mbh_op *q8_next(const mbh_op *op) { const mbh_op *nx = op + 1; return nx->kind == MBH_NONE ? nx + 1 : nx; }
static void q8_cplan(const mbh_op *op, int pfin, uint32_t wofs, q8cp *p)
{
    const int mode = op->ip[1], IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], S = op->ip[8], P = op->ip[9];
    const int OH = op->ip[10], OW = op->ip[11], N = op->ip[12], opitch = op->ip[13], ocoff = op->ip[14];
    const int Kp = op->ip[16], kt = op->ip[17];
    const int nct = N >> 5, np = mode == 0 ? 1 : 2, nbank = np, IWp = IW + 2 * pin;
    const int fast = (C & 31) == 0, rsb = mode == 0 ? N : 2 * N, nw = mbh_nworkers();
    const int ph = op->ip[23] == 1 && S == 1 && KH == 3 && op->ip[7] == 3 && P == 1 && pin == 1 && (C == 64 || (C & 127) == 0) &&
                   !(getenv_q8_noph());                        /* plan flag ip[23]: phase layout */
    const int Wgp = ((OW >> 2) + 15) & ~15, tpr = Wgp >> 4;
#define NRT(rb) (ph ? (rb) * tpr : ((rb) * OW + 63) >> 6)
    const int st32 = op->ip[22] == 1;
    const int dsk = (op->nout > 0 && mode == 0 && !ph && !st32 && fast && op->kt && op->nout == C / 32) ? op->nout : 0;   /* fused ds */
    const int direct = (op->n0 != 0 && !(g_q8x & 4)) || ((g_q8x & (1u << 24)) && !(g_q8x & 4) && !op->n0);
    const int skdir = (g_q8x & Q8X_DIO) && mode >= 2 && op->n1 && N >= 128;          /* skip read in place */
    const int ydir = (g_q8x & Q8X_DIO) && op->n2 && !(op->flags & 1) && !(op->M & 16) && ocoff == 0 && opitch == (mode == 1 ? 2 * N : N) && N >= 128;
    const int fpool = (op->flags & 1) != 0;                     /* stem + maxpool fused: out0 = the pooled tensor */
    const mbh_op *nx = q8_next(op);
    memset(p, 0, offsetof(q8cp, bo));
    memcpy(&p->knonce, &op->fp[6], 4);
    if (!p->knonce) { p->kop = *op; p->knx = *nx; }
    p->kp = op; p->nx = nx; p->ktop = g_q8top; p->kvs = g_vtcm_size; p->kx = g_q8x; p->kv = g_q8v;
    p->kwofs = wofs; p->kpfin = pfin; p->wofs = wofs;
    p->ph = ph; p->st32 = st32; p->fast = fast; p->dsk = dsk; p->direct = direct; p->skdir = skdir; p->ydir = ydir; p->fpool = fpool;
    p->Wgp = Wgp; p->tpr = tpr;
    if (fpool && (!st32 || (OH & 1))) { p->rc = AEE_EBADPARM; return; }
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * nbank * BANK, rowb = (uint32_t)IWp * C;
    p->wb = wb; p->bb = bb;
    /* weights: at offset 0, or where the previous conv prefetched them; the next conv's weights (Q8X_WPF) go below
     * them when they fit there, else right above, and this conv's scratch starts after both */
    const uint32_t cur_end = al(wofs + al(wb, 2048) + bb, 2048);
    p->Wv = V + wofs;
    p->Bv = p->Wv + al(wb, 2048);
    int pfnext = (g_q8x & Q8X_WPF) && op->n2 && nx->kind == MBH_Q8 && nx->ip[0] == 2 && ((nx->flags >> 4) & Q8X_WPF) && !(nx->M & 1);
    uint32_t nwb = 0, nbb = 0, nofs = 0, nsz = 0;
    int nnct = 0, nkt = 0;
    if (pfnext) {
        nnct = nx->ip[12] >> 5; nkt = nx->ip[17];
        nwb = (uint32_t)nnct * nkt * WT8; nbb = (uint32_t)nnct * (nx->ip[1] == 0 ? 1 : 2) * BANK;
        nsz = al(al(nwb, 2048) + nbb, 2048);
        nofs = nsz <= wofs ? 0 : cur_end;
        if (nofs + nsz > g_vtcm_size || nofs + nsz + (uint32_t)nx->nt > g_vtcm_size + (uint32_t)op->nt || nnct > 16) pfnext = 0;
    }
q8_replan:
    off = pfnext && nofs + nsz > cur_end ? nofs + nsz : cur_end;
    const uint32_t dswb = (uint32_t)nct * dsk * WT8, dsbb = (uint32_t)nct * 2 * BANK;
    if (dsk) { p->dsW = V + off; off = al(off + dswb, 2048); p->dsB = V + off; off = al(off + dsbb, 2048); }
    if (!fast) { p->stage = V + off; off = al(off + (uint32_t)nw * 4 * (Kp + 128) + 512, 2048); }
    int R = fpool ? 8 : (ph ? 2560 : 1280) / OW;              /* rows per block (VTCM-checked below) */
    if (!fpool && !ph && OW <= 40 && (g_q8x >> 8 & 0xff)) R = (int)((g_q8x >> 8 & 0xff) * 64) / OW;   /* option: block pixels / 64 (layers 3-4) */
    if (!fpool && ph && (g_q8x >> 16 & 0xff)) R = (int)(g_q8x >> 16 & 0xff);                  /* option: phase-layout rows */
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    uint32_t need = 0;
    for (;; R--) {
        const int nrt = NRT(R), nrow = (R - 1) * S + KH;
        const uint32_t abuf = st32 ? (uint32_t)nrow * (OW >> 2) * 128 + 8192 :
                              ph ? (uint32_t)(3 * (C >> 5)) * (R + 2) * Wgp * 128 + 8192 : (uint32_t)nrt * kt * TILE;
        need = (direct ? 2048 : 3 * al((uint32_t)nrow * rowb + 256, 2048)) + 2 * al(abuf, 2048) + 2 * (uint32_t)nrt * nct * np * TILE +
               (fpool ? 3 : 2) * al((uint32_t)nrt * 64 * rsb, 2048) +
               (fpool ? 2 * al((uint32_t)(R / 2) * ((OW / 2) * N + 128), 2048) + (uint32_t)nw * (OW * N + 512) : 0) +
               (mode >= 2 ? (skdir ? 0 : 4 * al((uint32_t)R * OW * (mode == 2 ? N : 2 * N) + 512, 2048)) + (ydir ? 0 : 2 * al((uint32_t)nrt * 64 * N, 2048)) : 0) +
               (dsk ? 2 * (uint32_t)nrt * nct * 2 * TILE : 0);
        if (off + need <= g_vtcm_size || R == 1) break;
    }
    if (off + need > g_vtcm_size && pfnext) { pfnext = 0; goto q8_replan; }   /* no room next to the prefetch (fused ds shifts placements) */
    if (off + need > g_vtcm_size) { p->rc = 0x70000022; return; }
    const int nrtm = NRT(R), nrowm = (R - 1) * S + KH;
    if (!direct) for (int i = 0; i < 3; i++) { p->slab[i] = V + off; off = al(off + (uint32_t)nrowm * rowb + 256, 2048); }
    off = al(off, 2048);                                        /* HMX activation tiles must be 2048-aligned */
    const int PL = (R + 2) * Wgp;
    const uint32_t abufm = st32 ? (uint32_t)nrowm * (OW >> 2) * 128 + 8192 :
                           ph ? (uint32_t)(3 * (C >> 5)) * PL * 128 + 8192 : (uint32_t)nrtm * kt * TILE;
    for (int i = 0; i < 2; i++) { p->tiles[i] = V + off; off = al(off + abufm, 2048); }
    for (int i = 0; i < 2; i++) { p->otl[i] = V + off; off = al(off + (uint32_t)nrtm * nct * np * TILE, 2048); }
    for (int i = 0; i < 2; i++) { p->ost[i] = V + off; off = al(off + (uint32_t)nrtm * 64 * rsb, 2048); }
    if (fpool) {
        p->ost3 = V + off; off = al(off + (uint32_t)nrtm * 64 * rsb, 2048);
        for (int i = 0; i < 2; i++) { p->pst[i] = V + off; off = al(off + (uint32_t)(R / 2) * ((OW / 2) * N + 128), 2048); }
        p->vmx = V + off; off = al(off + (uint32_t)nw * (OW * N + 512), 2048);
    }
    if (dsk) for (int i = 0; i < 2; i++) { p->dsot[i] = V + off; off = al(off + (uint32_t)nrtm * nct * 2 * TILE, 2048); }
    if (mode >= 2) {
        if (!skdir) for (int i = 0; i < 4; i++) { p->skv[i] = V + off; off = al(off + (uint32_t)R * OW * (mode == 2 ? N : 2 * N) + 512, 2048); }
        if (!ydir) for (int i = 0; i < 2; i++) { p->ost8[i] = V + off; off = al(off + (uint32_t)nrtm * 64 * N, 2048); }
    }
    const uint16_t *BO, *BR;            /* row blocks: first row, rows (Q8V_RAMP: small first / last block) */
    const int nblk = q8_blocks(op, (g_q8v & Q8V_RAMP) && !fpool && !st32, OH, OW, ph ? tpr : 0, R, &BO, &BR);
    if (dsk && (op->M & 32)) for (int b = 0; b < nblk; b++) if ((BO[b] * OW) & 63) { p->rc = 0x7000000c; return; }   /* ds tiles in place: blocks on tiles */
    memcpy(p->bo, BO, (size_t)nblk * 2); memcpy(p->br, BR, (size_t)nblk * 2);
    p->R = R; p->nblk = nblk; p->nrtm = nrtm; p->nrowm = nrowm; p->PL = PL; p->abufm = abufm; p->dswb = dswb; p->dsbb = dsbb;
    p->pfnext = pfnext; p->nofs = nofs; p->nsz = nsz; p->nwb = nwb; p->nbb = nbb; p->nnct = nnct; p->nkt = nkt;
    /* next conv's weights: issued at the start when this conv issues no later DMA of its own (in-place input, skip and
     * output), else after its final drain */
    p->pfclean = direct && (mode < 2 || skdir) && ydir && !fpool;
#undef NRT
}
static inline uint32_t q8_gen(const mbh_op *o) { uint32_t v; memcpy(&v, &o->fp[6], 4); return v; }
static const q8cp *q8_cplan_get(const mbh_op *op, int pfin, uint32_t wofs)
{
    q8cp *c = &g_cp[((uintptr_t)op / sizeof(mbh_op)) & 63];
    const mbh_op *nx = q8_next(op);
    const uint32_t gen = q8_gen(op);
    if ((g_q8v & Q8V_PLC) && c->kp == op && c->kpfin == pfin && c->kwofs == wofs && c->kvs == g_vtcm_size && c->ktop == g_q8top &&
        c->kx == g_q8x && c->kv == g_q8v && c->nx == nx &&
        (gen ? c->knonce == gen && q8_gen(nx) == gen : !memcmp(&c->kop, op, sizeof *op) && !memcmp(&c->knx, nx, sizeof *op)))
        { g_q8stat[12]++; return c; }
    g_q8stat[13]++;
    q8_cplan(op, pfin, wofs, c);
    return c;
}
/* Q8V_XPK (round 5): the shared VTCM plan of a conv pair. When the next table entry B is a generic conv (fast im2col,
 * not phase / stem layout) reading this conv's arena output in place, this conv's workers pack B's block 0 into a
 * slot of VTCM that is free both in this conv's last two steps (its last HMX step: its weights, its HMX input tiles,
 * the output tiles / staging / skip buffers, B's prefetched weights; the assemble-only tail: all but the weights and
 * HMX input) and in B's step 0 (B's weights, ds weights, tiles[1], output tiles 0, skip buffers 0 / 1, the prefetch slot
 * of the conv after B): B's own tiles[0] when that is free, else the lowest free gap. A B pack unit of output row r
 * reads A rows r S - P .. r S - P + KH - 1; it goes into the last HMX step when those rows are all in A's blocks before
 * the last one (assembled by the end of that step), else into the tail, and waits for its rows' out units through
 * per-row completion counters (out units come first in the unit order: no deadlock). B starts with HMX(0) on the
 * slot. Same tiles, same arithmetic: byte-identical. */
static struct { const mbh_op *op; uint8_t *slot; uint32_t seq, wofs, vs; int pfin; } g_xpk;
static atomic_int g_rdone[256];
typedef struct { uint32_t lo, hi; } q8iv;
static int q8_iv_add(q8iv *v, int n, const uint8_t *p, uint32_t bytes)
{
    if (p && bytes) { v[n].lo = (uint32_t)(p - g_vtcm); v[n].hi = (uint32_t)(p - g_vtcm) + al(bytes, 2048); n++; }
    return n;
}
static int q8_iv_free(const q8iv *v, int n, uint32_t at, uint32_t sz)
{
    for (int k = 0; k < n; k++) if (at < v[k].hi && at + sz > v[k].lo) return 0;
    return 1;
}

/* Q8V_XPK decision for producer op with plan c (once per plan; needs the host table generation, else no XPK) */
static void q8_xplan(const mbh_op *op, q8cp *c)
{
    c->xdone = 1;
    c->xb = NULL;
    const int mode = op->ip[1], OH = op->ip[10], OW = op->ip[11], N = op->ip[12], opad = op->ip[15];
    const int nct = N >> 5, np = mode == 0 ? 1 : 2, nblk = c->nblk;
    const int gen_rt = (op->M & 16) && op->n2 && !(op->flags & 1) && (mode == 0 || mode == 1);
    const int stem_rt = (op->M & 8) && (op->flags & 1) && op->n2 && N == 64;
    if (!c->knonce || !c->ydir || c->fpool || c->st32 || gen_rt || stem_rt || mode == 1 || OH > 256 || c->rc) return;
    const mbh_op *b = c->nx;
    const uint32_t vs = op->nt > 0 ? g_vtcm_size + (uint32_t)op->nt : g_vtcm_size;
    if (!(b->kind == MBH_Q8 && b->ip[0] == 2 && !(b->M & (1 | 16 | 256)) && !((b->M & 8) && (g_q8x & 0x80)) && !(b->flags & 1) &&
          (b->flags >> 4) == g_q8x && !memcmp(&b->fp[7], &g_q8v, 4) && b->n0 == op->n2 && b->in0 == op->out0 && b->ip[2] == OH &&
          b->ip[3] == OW && b->ip[4] == N && b->ip[5] == opad && b->ip[22] != 1 && (b->nt <= 0 || (uint32_t)b->nt + (1u << 20) <= vs)))
        return;
    const uint32_t xvs = b->nt > 0 ? vs - (uint32_t)b->nt : vs;
    const int xpfin = c->pfnext;                                /* c->nx == b: the prefetch, when on, is b's */
    const uint32_t xwofs = xpfin ? c->nofs : 0;
    const uint32_t vsa = g_vtcm_size;
    g_vtcm_size = xvs;
    const q8cp *xp = q8_cplan_get(b, xpfin, xwofs);
    g_vtcm_size = vsa;
    if (xp->rc || xp->ph || xp->st32 || !xp->fast || !xp->direct || xp->fpool || xp->nblk < 1) return;
    const int bS = b->ip[8], bP = b->ip[9], bKH = b->ip[6], bOW = b->ip[11], bkt = b->ip[17];
    const int xR0 = xp->br[0];
    int xrH = 0;
    /* rows [0, xrH) in the last HMX step: their A rows end before A's last block */
    const int lastb = nblk >= 2 ? c->bo[nblk - 1] : 0;
    while (xrH < xR0 && xrH * bS - bP + bKH - 1 < lastb) xrH++;
    if (nblk < 2) xrH = 0;
    const uint32_t ssz = (uint32_t)((xR0 * bOW + 63) >> 6) * bkt * TILE;
    const uint32_t rowb = (uint32_t)(op->ip[3] + 2 * op->ip[5]) * op->ip[4];
    q8iv iv[40];
    int n = 0;
    for (int i = 0; i < 2; i++) n = q8_iv_add(iv, n, c->otl[i], (uint32_t)c->nrtm * nct * np * TILE);
    for (int i = 0; i < 2; i++) n = q8_iv_add(iv, n, c->ost[i], (uint32_t)c->nrtm * 64 * (mode == 0 ? N : 2 * N));
    for (int i = 0; i < 4; i++) n = q8_iv_add(iv, n, c->skv[i], (uint32_t)c->R * OW * (mode == 2 ? N : 2 * N) + 512);
    for (int i = 0; i < 2; i++) n = q8_iv_add(iv, n, c->ost8[i], (uint32_t)c->nrtm * 64 * N);
    for (int i = 0; i < 2; i++) n = q8_iv_add(iv, n, c->dsot[i], (uint32_t)c->nrtm * nct * 2 * TILE);
    for (int i = 0; i < 3; i++) n = q8_iv_add(iv, n, c->slab[i], (uint32_t)c->nrowm * rowb + 256);
    n = q8_iv_add(iv, n, c->stage, (uint32_t)mbh_nworkers() * 4 * (op->ip[16] + 128) + 512);
    n = q8_iv_add(iv, n, c->dsW, c->dswb); n = q8_iv_add(iv, n, c->dsB, c->dsbb);
    if (c->pfnext) n = q8_iv_add(iv, n, g_vtcm + c->nofs, c->nsz);
    /* B's step 0 */
    const int bmode = b->ip[1], bN = b->ip[12], bnct = bN >> 5, bnp = bmode == 0 ? 1 : 2;
    n = q8_iv_add(iv, n, xp->Wv, (uint32_t)(xp->Bv - xp->Wv) + xp->bb);
    n = q8_iv_add(iv, n, xp->dsW, xp->dswb); n = q8_iv_add(iv, n, xp->dsB, xp->dsbb);
    if (xp->nblk > 1) n = q8_iv_add(iv, n, xp->tiles[1], xp->abufm);
    n = q8_iv_add(iv, n, xp->otl[0], (uint32_t)xp->nrtm * bnct * bnp * TILE);
    n = q8_iv_add(iv, n, xp->dsot[0], (uint32_t)xp->nrtm * bnct * 2 * TILE);
    for (int i = 0; i < 2; i++) n = q8_iv_add(iv, n, xp->skv[i], (uint32_t)xp->R * bOW * (bmode == 2 ? bN : 2 * bN) + 512);
    if (xp->pfnext) n = q8_iv_add(iv, n, g_vtcm + xp->nofs, xp->nsz);
    /* A's last HMX step (when B rows go there): A's weights + banks and HMX input tiles; no slot then: all rows in the tail */
    const int n0 = n;
    n = q8_iv_add(iv, n, c->Wv, (uint32_t)(c->Bv - c->Wv) + c->bb); n = q8_iv_add(iv, n, c->tiles[(nblk - 1) & 1], c->abufm);
    const uint32_t top = vsa < xvs ? vsa : xvs;
    uint32_t at = 0;
    for (int pass = xrH > 0 ? 0 : 1; pass < 2; pass++) {
        if (pass == 1) { n = n0; xrH = 0; }
        at = (uint32_t)(xp->tiles[0] - g_vtcm);
        if (!(at + ssz <= top && q8_iv_free(iv, n, at, ssz)))
            for (at = 0;;) {
                int moved = 0;
                for (int k = 0; k < n; k++) if (at < iv[k].hi && at + ssz > iv[k].lo) { at = iv[k].hi; moved = 1; }
                if (!moved) break;
            }
        if (at + ssz <= top) break;
    }
    if (at + ssz > top) return;
    c->xb = b; c->xp = xp; c->xs = g_vtcm + at; c->xrH = xrH; c->xR0 = xR0; c->xupr = (bOW / 4 + 7) / 8;
    c->xpfin = xpfin; c->xwofs = xwofs; c->xvs = xvs;
}

static int q8_conv(const mbh_op *op, uint8_t *base)
{
    if (op->M & 1) return q8_conv_rt(op, base);
    if ((op->M & 8) && (g_q8x & 0x80)) return q8_stem_rt(op, base);
    if (op->M & 256) return q8_conv_s2f(op, base);                /* Q8V_S2F: input as parity flat planes */
    g_ststr = 0;
    const uint64_t tq0 = g_q8cur ? mbh_qt() : 0;
    const int mode = op->ip[1], IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], S = op->ip[8], P = op->ip[9];
    const int OH = op->ip[10], OW = op->ip[11], N = op->ip[12], opitch = op->ip[13], ocoff = op->ip[14], opad = op->ip[15];
    const int kt = op->ip[17], spitch = op->ip[18], spad = op->ip[19];
    const int nct = N >> 5, np = mode == 0 ? 1 : 2, nbank = np, IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    const int nw = mbh_nworkers();
    const int st32 = op->ip[22] == 1;
    const int ph0 = op->ip[23] == 1 && S == 1 && KH == 3 && op->ip[7] == 3 && P == 1 && pin == 1 && (C == 64 || (C & 127) == 0) && !(getenv_q8_noph());
    const int dsk0 = (op->nout > 0 && mode == 0 && !ph0 && !st32 && (C & 31) == 0 && op->kt && op->nout == C / 32) ? op->nout : 0;
    if (op->nout > 0 && !dsk0) return 0x7000000b;
    if (st32 && (S != 2 || KH != 7 || (OW & 63) || (C != 1 && C != 4) || kt != 7 || mode)) return AEE_EBADPARM;
    if ((N & 31) || (OW & 3) || (nct > 2 && (nct & 3)) || nct == 1 || (mode && (nct & 1))) return AEE_EBADPARM;
    const uint8_t *X = q8a(base, op->in0, op->n0), *Sk = q8a(base, op->in1, op->n1);
    if ((g_q8x & (1u << 24)) && !(g_q8x & 4) && !op->n0) mbh_inval(X, (uint32_t)(op->ip[2] + 2 * pin) * IWp * C);   /* debug: DDR in place */
    uint8_t *Y = q8a(base, op->out0, op->n2);
    const int gen_rt = (op->M & 16) && op->n2 && !(op->flags & 1) && (mode == 0 || mode == 1);
    const int grt_phi = (op->K >> 16) & 255, grt_es = mode == 1 ? 2 : 1;
    const int grt_fl = (op->N & 0x10000) != 0, grt_P = grt_fl ? (op->N & 0xffff) : op->N * 64;     /* Q8V_FRT: flat planes */
    const uint32_t grt_RS = (uint32_t)grt_P * 32 * grt_es, grt_PS = grt_fl ? q8_fps(OH, grt_P) * grt_es : (uint32_t)(OH + 2) * grt_RS;
    if (gen_rt) {
        if ((grt_phi & 3) || grt_phi < 4 || (!grt_fl && op->N * 64 < OW + grt_phi + 4) || (grt_fl && (grt_P < OW + 2 || grt_phi != 32))) return 0x7000000a;
        if (mode == 0)
            for (int cb = 0; cb < nct; cb++) {
                uint8_t *pl0 = Y + cb * grt_PS;
                zfill(pl0, grt_RS); zfill(pl0 + (size_t)(OH + 1) * grt_RS, grt_fl ? grt_PS - (uint32_t)(OH + 1) * grt_RS : grt_RS);
                for (int y = 1; y <= OH; y++) {
                    vst(pl0 + (size_t)y * grt_RS + (size_t)(grt_phi - 4) * 32, Q6_V_vzero());
                    vst(pl0 + (size_t)y * grt_RS + (size_t)(OW + grt_phi) * 32, Q6_V_vzero());
                }
            }
    }
    const int stem_rt = (op->M & 8) && (op->flags & 1) && op->n2 && N == 64;   /* stem writes RT planes (phi = K >> 16) */
    const int srt_phi = (op->K >> 16) & 255, srt_Tpr = op->N;
    const uint32_t srt_RS = (uint32_t)srt_Tpr * TILE, srt_PS = (uint32_t)(OH / 2 + 2) * srt_RS;
    if (stem_rt) {
        if ((srt_phi & 3) || srt_phi < 4 || srt_Tpr * 64 < OW / 2 + srt_phi + 4) return 0x70000006;
        for (int cb = 0; cb < 2; cb++) { zfill(Y + cb * srt_PS, srt_RS); zfill(Y + cb * srt_PS + (size_t)(OH / 2 + 1) * srt_RS, srt_RS); }
    } else if (op->n2 && opad && ocoff == 0 && !gen_rt) {
        if (op->flags & 1) q8_zero_border(Y, OH / 2, OW / 2, opad, N);
        else q8_zero_border(Y, OH, OW, opad, opitch);
    }
    /* ---- VTCM plan (q8_cplan) ---- */
    const int pfin = g_pfop == op;
    g_pfop = NULL;
    const uint32_t wofs = pfin ? g_pfofs : 0;
    /* this conv's block 0 already packed by the previous conv (Q8V_XPK), for exactly this plan key */
    const int xin = (g_q8v & Q8V_XPK) && g_xpk.op == op && g_xpk.seq + 1 == g_q8seq && g_xpk.pfin == pfin && g_xpk.wofs == wofs &&
                    g_xpk.vs == g_vtcm_size;
    uint8_t *const xslot = g_xpk.slot;
    g_xpk.op = NULL;
    const q8cp *pl = q8_cplan_get(op, pfin, wofs);
    if (pl->rc) return pl->rc;
    const int ph = pl->ph, fast = pl->fast, dsk = pl->dsk, direct = pl->direct, skdir = pl->skdir, ydir = pl->ydir, fpool = pl->fpool;
    const int Wgp = pl->Wgp, tpr = pl->tpr, R = pl->R, nblk = pl->nblk, PL = pl->PL;
    const int pfnext = pl->pfnext, nnct = pl->nnct, nkt = pl->nkt;
    const uint32_t nofs = pl->nofs, nwb = pl->nwb, nbb = pl->nbb, wb = pl->wb, bb = pl->bb, dswb = pl->dswb, dsbb = pl->dsbb;
    const uint32_t rowb = (uint32_t)IWp * C;
    const mbh_op *nx = pl->nx;
    uint8_t *Wv = pl->Wv, *Bv = pl->Bv, *dsW = pl->dsW, *dsB = pl->dsB, *stage = pl->stage, *vmx = pl->vmx;
    uint8_t *const *slab = pl->slab, *const *tiles = pl->tiles, *const *otl = pl->otl, *const *ost = pl->ost, *const *pst = pl->pst;
    uint8_t *const *dsot = pl->dsot, *const *skv = pl->skv, *const *ost8 = pl->ost8;
    const uint16_t *BO = pl->bo, *BR = pl->br;
    (void)wb;
#define NRT(rb) (ph ? (rb) * tpr : ((rb) * OW + 63) >> 6)
    uint8_t *ostb[3] = {ost[0], ost[1], pl->ost3};
#define OSTB(b) (fpool ? ostb[(b) % 3] : ost[(b) & 1])
    /* ---- Q8V_XPK producer side: the decision is part of the cached plan (q8_xplan); per call only the consumer's plan
     * key is re-checked and the row counters reset ---- */
    if ((g_q8v & Q8V_XPK) && !pl->xdone) q8_xplan(op, (q8cp *)pl);
    const mbh_op *xb = (g_q8v & Q8V_XPK) ? pl->xb : NULL;
    const q8cp *xp = pl->xp;
    if (xb && !(xp->kp == xb && xp->kpfin == pl->xpfin && xp->kwofs == pl->xwofs && xp->kvs == pl->xvs && xp->knonce == pl->knonce && xp->knonce)) xb = NULL;
    uint8_t *xs = pl->xs;
    const int xrH = pl->xrH, xR0 = pl->xR0, xupr = pl->xupr;
    if (xb) for (int y = 0; y < OH; y++) atomic_store_explicit(&g_rdone[y], 0, memory_order_relaxed);
    if (g_q8cur) g_q8cur[14] += mbh_qt() - tq0;
    if (xb) g_q8stat[14]++;
    if (xin) g_q8stat[15]++;
    g_q8stat[6]++;
    if (g_q8cur) g_q8cur[7] = (uint64_t)nblk;
    /* ---- loads: weights + banks first, then the first two slabs ---- */
    int dsdma = -1;
    if (dsk) { mbh_dma_1d(dsW, base + op->in2, dswb); dsdma = mbh_dma_1d(dsB, base + op->cs, dsbb); }
    const int bdma = pfin ? g_pfbk : mbh_dma_1d(Bv, base + op->bank, bb);
    int wsl[16];                          /* weights stream in per column tile (after slab 0): HMX(0) starts on panel 0 */
    int sdma[3] = {-1, -1, -1}, odma[2] = {-1, -1}, pdma[2] = {-1, -1};
    const int nstep = nblk + (fpool ? 1 : 0);
#define BLK_RB(b) ((int)BR[b])
    for (int b = 0; b < 2 && b < nblk; b++) {
        if (b == 1)
            for (int c = 0; c < nct; c++)
                wsl[c] = pfin ? g_pfw[c] : mbh_dma_1d(Wv + (size_t)c * kt * WT8, base + op->w + (size_t)c * kt * WT8, (uint32_t)kt * WT8);
        const int oy0 = BO[b], Rb = BLK_RB(b), y0 = oy0 * S - P + pin, nrow = (Rb - 1) * S + KH;
        sdma[b] = direct ? -1 : mbh_dma_1d(slab[b], X + (size_t)y0 * rowb, (uint32_t)nrow * rowb);
        if (skdir) { }
        else if (mode == 2) sdma[b] = mbh_dma_2d(skv[b & 3], Sk + ((size_t)(oy0 + spad) * (OW + 2 * spad) + spad) * spitch, (uint32_t)OW * spitch,
                                            (uint32_t)Rb, (uint32_t)OW * spitch, (uint32_t)(OW + 2 * spad) * spitch);
        else if (mode == 3) sdma[b] = mbh_dma_1d(skv[b & 3], Sk + (size_t)oy0 * OW * spitch, (uint32_t)Rb * OW * spitch);
    }
    if (nblk == 1)
        for (int c = 0; c < nct; c++)
            wsl[c] = pfin ? g_pfw[c] : mbh_dma_1d(Wv + (size_t)c * kt * WT8, base + op->w + (size_t)c * kt * WT8, (uint32_t)kt * WT8);
    const int pfclean = pl->pfclean;
#define Q8_PF_ISSUE() do { \
        g_pfbk = mbh_dma_1d(g_vtcm + nofs + al(nwb, 2048), base + nx->bank, nbb); \
        for (int c = 0; c < nnct; c++) \
            g_pfw[c] = mbh_dma_1d(g_vtcm + nofs + (size_t)c * nkt * WT8, base + nx->w + (size_t)c * nkt * WT8, (uint32_t)nkt * WT8); \
        g_pfop = nx; g_pfofs = nofs; \
    } while (0)
    if (pfnext && pfclean) Q8_PF_ISSUE();
    g_q8stat[7] += pfin; g_q8stat[8] += pfnext; g_q8stat[9] += pfnext && pfclean;
    cv_ctx cx;
    memset(&cx, 0, sizeof cx);
    cx.op = op;
    cx.fast = fast;
    cx.upr = (OW / 4 + 7) / 8;
    cx.ph = ph;
    cx.PL = PL;
    cx.Wgp = Wgp;
    cx.st32 = st32;
    cx.oupr = (OW / 4 + 3) / 4;
    cx.tpr = ph ? tpr : 0;
    if (st32) cx.upr = (OW >> 2) >> 4;
    if (xb) {
        cx.xop = xb; cx.xupr = xupr; cx.rdone = g_rdone;
        cx.xpk = (cv_blk){.slab = q8a(base, xb->in0, xb->n0) + (size_t)(-xb->ip[9] + xb->ip[5]) * ((size_t)(xb->ip[3] + 2 * xb->ip[5]) * xb->ip[4]),
                          .y0 = -xb->ip[9] + xb->ip[5], .tiles = xs, .stage = NULL, .oy0 = 0, .Rb = xR0, .rows = xR0 * xb->ip[11]};
    }
    /* pack block 0 (alone), unless the previous conv packed it into xslot */
    uint64_t t0 = mbh_qt();
    if (g_q8cur) g_q8cur[15] += t0 - tq0;
    mbh_dma_wait(sdma[0]);
    uint64_t t1 = mbh_qt();
    g_q8stat[0] += t1 - t0;
    if (g_q8cur) g_q8cur[12] += t1 - tq0;
    if (!xin) {
        cx.pk = (cv_blk){.slab = direct ? X + (size_t)(-P + pin) * rowb : slab[0], .y0 = -P + pin, .tiles = tiles[0], .stage = stage, .oy0 = 0, .Rb = BLK_RB(0), .rows = BLK_RB(0) * OW};
        cx.npk = (st32 ? (BLK_RB(0) - 1) * S + KH : BLK_RB(0) + (ph ? 2 : 0)) * cx.upr;
        cx.nout = 0;
        atomic_init(&cx.next, 0);
        mbh_parallel(cv_task, &cx, nw);
    }
    uint64_t t2 = mbh_qt();
    g_q8stat[1] += t2 - t1;
    if (g_q8cur) g_q8cur[13] += t2 - t1;
    mbh_dma_wait(bdma);
    if (dsdma >= 0) mbh_dma_wait(dsdma);
    g_q8stat[5] += mbh_qt() - t2;
    if (g_q8cur) g_q8cur[1] += mbh_qt() - tq0;
    cx.vmx = vmx;
    for (int b = 0; b <= nstep; b++) {
        /* this step: HMX(b) [b < nblk], pack(b + 1) [b + 1 < nblk], assemble(b - 1) [1 <= b <= nblk], fused
         * maxpool(b - 2) [2 <= b <= nblk + 1]; Q8V_XPK: B's block-0 rows [0, xrH) in step nblk - 1, the rest in the tail */
        uint64_t ta = mbh_qt();
        if (b + 1 < nblk) mbh_dma_wait(sdma[(b + 1) % 3]);
        if (b + 2 < nblk) {
            const int bb2 = b + 2, oy0 = BO[bb2], Rb = BLK_RB(bb2), y0 = oy0 * S - P + pin, nrow = (Rb - 1) * S + KH;
            sdma[bb2 % 3] = direct ? -1 : mbh_dma_1d(slab[bb2 % 3], X + (size_t)y0 * rowb, (uint32_t)nrow * rowb);
            if (skdir) { }
            else if (mode == 2) sdma[bb2 % 3] = mbh_dma_2d(skv[bb2 & 3], Sk + ((size_t)(oy0 + spad) * (OW + 2 * spad) + spad) * spitch,
                                                     (uint32_t)OW * spitch, (uint32_t)Rb, (uint32_t)OW * spitch, (uint32_t)(OW + 2 * spad) * spitch);
            else if (mode == 3) sdma[bb2 % 3] = mbh_dma_1d(skv[bb2 & 3], Sk + (size_t)oy0 * OW * spitch, (uint32_t)Rb * OW * spitch);
        }
        if (b >= 1 && odma[(b - 1) & 1] >= 0) mbh_dma_wait(odma[(b - 1) & 1]);      /* staging (b - 1) free (block b - 3) */
        if (b >= 2 && pdma[b & 1] >= 0) mbh_dma_wait(pdma[b & 1]);                  /* pooled staging (block b - 4) */
        uint64_t tb = mbh_qt();
        g_q8stat[0] += tb - ta;
        if (g_q8cur) g_q8cur[2] += tb - ta;
        cx.npk = 0;
        if (b + 1 < nblk) {
            const int b1 = b + 1, oy0 = BO[b1], Rb = BLK_RB(b1);
            cx.pk = (cv_blk){.slab = direct ? X + (size_t)(oy0 * S - P + pin) * rowb : slab[b1 % 3], .y0 = oy0 * S - P + pin, .tiles = tiles[b1 & 1], .stage = stage, .oy0 = oy0, .Rb = Rb, .rows = Rb * OW};
            cx.npk = (st32 ? (Rb - 1) * S + KH : Rb + (ph ? 2 : 0)) * cx.upr;
        }
        cx.nout = 0;
        cx.npool = 0;
        cx.nxp = 0;
        if (xb && b == nblk - 1) { cx.xr0 = 0; cx.nxp = xrH * xupr; }
        if (xb && b == nblk) { cx.xr0 = xrH; cx.nxp = (xR0 - xrH) * xupr; }
        if (fpool && b >= 2) {
            const int b2 = b - 2;
            cx.pcur = OSTB(b2);
            cx.pprev = b2 > 0 ? OSTB(b2 - 1) + (size_t)(R - 1) * OW * N : NULL;
            cx.pdst = pst[b2 & 1];
            cx.npool = BLK_RB(b2) / 2;
        }
        if (b >= 1 && b <= nblk) {
            const int b0 = b - 1, Rb = BLK_RB(b0);
            cx.otiles = otl[b0 & 1];
            cx.ost = OSTB(b0);
            cx.ost8 = ost8[b0 & 1];
            cx.sk = skv[b0 & 3];
            cx.skd = skdir ? Sk : NULL;
            cx.yd = ydir ? Y : NULL;
            cx.rtY = gen_rt ? Y : NULL; cx.rtPS = grt_PS; cx.rtRS = grt_RS; cx.rtphi = grt_phi;
            cx.dso = dsot[b0 & 1]; cx.dsY = dsk && !(op->M & 32) ? g_q8top - op->kt : NULL;   /* M bit 5: HMX writes the ds tiles in place */
            cx.ooy0 = BO[b0];
            cx.orows = Rb * OW;
            cx.nout = Rb * cx.oupr;
        }
        atomic_init(&cx.next, 0);
        if (b < nblk) {
            const int nrt = NRT(BLK_RB(b));
            const uint8_t *tb0 = b == 0 && xin ? xslot : tiles[b & 1];
            mbh_launch(cv_task, &cx, nw);
            g_wslot = b == 0 ? wsl : NULL;
            uint64_t tc = mbh_qt();
            if (st32) hmx_run_st(tb0, Wv, Bv, otl[b & 1], nrt, nct, OW >> 2);
            else if (ph) hmx_run_ph(tb0, Wv, Bv, nbank, otl[b & 1], nrt, nct, C >> 5, Wgp, PL, np);
            else hmx_run(tb0, Wv, Bv, nbank, otl[b & 1], nrt, nct, 0, nct, kt, np);
            if (dsk) hmx_run_ds(tb0, kt, 4 * dsk, dsk, dsW, dsB,
                                (op->M & 32) ? g_q8top - op->kt + (size_t)((BO[b] * OW) >> 6) * nct * 2 * TILE : dsot[b & 1], nrt, nct);
            uint64_t td = mbh_qt();
            g_wslot = NULL;
            g_q8stat[2] += td - tc;
            mbh_join(cv_task, &cx);
            g_q8stat[1] += mbh_qt() - td;
            if (g_q8cur) { g_q8cur[3] += td - tc; g_q8cur[5] += mbh_qt() - td; }
        } else {
            uint64_t tc = mbh_qt();
            mbh_parallel(cv_task, &cx, nw);
            g_q8stat[3] += mbh_qt() - tc;
            if (g_q8cur) g_q8cur[6] += mbh_qt() - tc;
        }
        if (fpool && b >= 2) {           /* pooled rows of block b - 2 -> the pooled tensor (padded, pad opad) */
            const int b2 = b - 2, p0 = b2 * R / 2, POW = OW / 2;
            if (stem_rt) {                    /* pooled NHWC rows -> RT planes (executor, HVX): 4 px x 64 ch -> 2 x (4 px x 32) */
                const HVX_Vector z = Q6_V_vzero();
                for (int r = 0; r < BLK_RB(b2) / 2; r++) {
                    const uint8_t *src = pst[b2 & 1] + (size_t)r * (POW * N + 128);
                    uint8_t *d0 = Y + (size_t)(p0 + r + 1) * srt_RS, *d1 = d0 + srt_PS;
                    for (int v = 0; v < POW / 4; v++) {
                        HVX_VectorPair D = Q6_W_vdeal_VVR(vld(src + v * 256 + 128), vld(src + v * 256), -32);
                        vst(d0 + (size_t)(4 * v + srt_phi) * 32, Q6_V_lo_W(D));
                        vst(d1 + (size_t)(4 * v + srt_phi) * 32, Q6_V_hi_W(D));
                    }
                    /* pad columns phi - 1 and POW + phi: their whole vectors are outside the interior (phi % 4 == 0) */
                    vst(d0 + (size_t)(srt_phi - 4) * 32, z); vst(d1 + (size_t)(srt_phi - 4) * 32, z);
                    vst(d0 + (size_t)(POW + srt_phi) * 32, z); vst(d1 + (size_t)(POW + srt_phi) * 32, z);
                }
            } else
            for (int r = 0; r < BLK_RB(b2) / 2; r++)
                pdma[b2 & 1] = mbh_dma_1d(Y + ((size_t)(p0 + r + opad) * (POW + 2 * opad) + opad) * N,
                                          pst[b2 & 1] + (size_t)r * (POW * N + 128), (uint32_t)POW * N);
        }
        if (b >= 1 && b <= nblk && !fpool && !ydir && !gen_rt) {   /* rows of block b - 1 -> output (interior of the padded layout / concat slice) */
            const int b0 = b - 1, oy0 = BO[b0], Rb = BLK_RB(b0);
            const uint8_t *src = mode >= 2 ? ost8[b0 & 1] : ost[b0 & 1];
            const int pb = mode == 1 ? 2 * N : N;
            for (int r = 0; r < Rb; r++) {
                uint8_t *dst = Y + ((size_t)(oy0 + r + opad) * OWp + opad) * opitch + ocoff;
                if (pb == opitch) odma[b0 & 1] = mbh_dma_1d(dst, src + (size_t)r * OW * pb, (uint32_t)OW * pb);
                else odma[b0 & 1] = mbh_dma_2d(dst, src + (size_t)r * OW * pb, (uint32_t)pb, (uint32_t)OW, (uint32_t)opitch, (uint32_t)pb);
            }
        }
    }
#undef BLK_RB
#undef NRT
#undef OSTB
    uint64_t tf = mbh_qt();
    if (!(pfnext && pfclean)) mbh_dma_drain();      /* clean + prefetching: own DMAs were all waited for */
    if (pfnext && !pfclean) Q8_PF_ISSUE();
#undef Q8_PF_ISSUE
    if (xb) { g_xpk.op = xb; g_xpk.slot = xs; g_xpk.seq = g_q8seq; g_xpk.pfin = pl->xpfin; g_xpk.wofs = pl->xwofs; g_xpk.vs = pl->xvs; }
    g_q8stat[4] += mbh_qt() - tf;
    if (g_q8cur) g_q8cur[6] += mbh_qt() - tf;
    return 0;
}

/* ======================= Q8_POOL: maxpool 3x3 s2 p1 on padded uint8 NHWC ======================= */
typedef struct {
    const uint8_t *slab; uint8_t *ost;
    int y0, oy0, rows, C, IWp, OW;
    uint8_t *vmax;                       /* per worker vertical-max row */
    atomic_int next;
} pool_ctx;

static void pool_task(void *vc, int w, int nw)
{
    (void)nw;
    pool_ctx *x = vc;
    const int C = x->C, rb = x->IWp * C, OW = x->OW;
    uint8_t *vm = x->vmax + (size_t)w * al((uint32_t)rb + 256, 128);
    for (;;) {
        const int r = atomic_fetch_add(&x->next, 1);
        if (r >= x->rows) break;
        const int oy = x->oy0 + r;
        const uint8_t *a = x->slab + (size_t)(2 * oy - x->y0) * rb;           /* padded rows 2oy, 2oy+1, 2oy+2 */
        for (int j = 0; j < rb; j += 128)
            vst(vm + j, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vld(a + j), vld(a + rb + j)), vld(a + 2 * rb + j)));
        uint8_t *o = x->ost + (size_t)r * (OW * C + 128);       /* +128: the last pixel's upper half lands in slack */
        for (int ox = 0; ox < OW; ox++) {
            const uint8_t *p = vm + (size_t)(2 * ox) * C;                     /* padded cols 2ox, 2ox+1, 2ox+2 */
            for (int c = 0; c < C; c += 128) {
                HVX_Vector m = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(vldu(p + c), vldu(p + C + c)), vldu(p + 2 * C + c));
                vstu(o + (size_t)ox * C + c, m);
            }
        }
    }
}

static int q8_pool(const mbh_op *op, uint8_t *base)
{
    const int IW = op->ip[2], C = op->ip[3], pin = op->ip[4], OH = op->ip[5], OW = op->ip[6], opad = op->ip[7];
    const int IWp = IW + 2 * pin, OWp = OW + 2 * opad, rb = IWp * C;
    if (pin != 1 || (C & 63)) return AEE_EBADPARM;
    uint8_t *V = g_vtcm;
    int R = 16;
    if (R > OH) R = OH;
    uint32_t off = 0;
    uint8_t *slab = V + off; off = al(off + (uint32_t)(2 * R + 1) * rb + 256, 2048);
    uint8_t *ost = V + off; off = al(off + (uint32_t)R * (OW * C + 128) + 256, 2048);
    uint8_t *vmx = V + off; off = al(off + MBH_MAXW * al((uint32_t)rb + 256, 128), 2048);
    if (off > g_vtcm_size) return 0x70000023;
    int odma = -1;
    for (int oy0 = 0; oy0 < OH; oy0 += R) {
        const int Rb = OH - oy0 < R ? OH - oy0 : R, y0 = 2 * oy0;
        if (odma >= 0) mbh_dma_wait(odma);
        mbh_dma_wait(mbh_dma_1d(slab, base + op->in0 + (size_t)y0 * rb, (uint32_t)(2 * Rb + 1) * rb));
        pool_ctx px = {.slab = slab, .ost = ost, .y0 = y0, .oy0 = oy0, .rows = Rb, .C = C, .IWp = IWp, .OW = OW, .vmax = vmx};
        atomic_init(&px.next, 0);
        mbh_parallel(pool_task, &px, mbh_nworkers());
        for (int r = 0; r < Rb; r++)
            odma = mbh_dma_1d(base + op->out0 + ((size_t)(oy0 + r + opad) * OWp + opad) * C, ost + (size_t)r * (OW * C + 128), (uint32_t)OW * C);
    }
    mbh_dma_drain();
    return 0;
}

/* ======================= Q8_IN: float NCHW -> padded uint8 NHWC ======================= */
typedef struct {
    const float *src;                    /* VTCM [C][rows][W] */
    uint8_t *ost;                        /* VTCM [rows][(W + 1) * Cs + 128] */
    int rows, C, Cs, W, ostr;
    float inv;
    uint8_t *yd;                         /* Q8V_INDIR: first interior byte of the block's first row in the VTCM output */
    int ydstr;                           /* its row stride */
    atomic_int next;
} in_ctx;

static inline HVX_Vector q8v(const float *x, HVX_Vector inv, HVX_Vector half, HVX_Vector lo, HVX_Vector hi)
{
    HVX_Vector w[4];
    const int A = (g_q8v & Q8V_AL2) && !((uintptr_t)x & 127);
    for (int j = 0; j < 4; j++) {
        HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(A ? vld(x + 32 * j) : vldu(x + 32 * j), inv);
        t = Q6_Vsf_vadd_VsfVsf(t, half);
        t = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(t, lo), hi);
        w[j] = Q6_Vw_equals_Vsf(t);
    }
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(w[3], w[2]), Q6_Vh_vpack_VwVw_sat(w[1], w[0]));
}

static void in_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    in_ctx *x = vc;
    const HVX_Vector inv = Q6_V_vsplat_R(*(const int32_t *)&x->inv), half = Q6_V_vsplat_R(0x3f000000),
                     lo = Q6_V_vzero(), hi = Q6_V_vsplat_R(0x437f0000);        /* 0.5f, 255.0f */
    const int W = x->W, nv = (W + 127) / 128;
    for (;;) {
        const int r = atomic_fetch_add(&x->next, 1);
        if (r >= x->rows) break;
        uint8_t *o = x->ost + (size_t)r * x->ostr;
        if (x->yd && !(W & 127)) {        /* rows written in place (unaligned stores, exactly W * Cs bytes per row) */
            uint8_t *d = x->yd + (size_t)r * x->ydstr;
            if (x->Cs == 1) {
                for (int v = 0; v < nv; v++) vstu(d + v * 128, q8v(x->src + (size_t)r * W + v * 128, inv, half, lo, hi));
                continue;
            }
            for (int v = 0; v < nv; v++) {
                HVX_Vector p[4];
                for (int c = 0; c < 4; c++)
                    p[c] = c < x->C ? q8v(x->src + ((size_t)c * x->rows + r) * W + v * 128, inv, half, lo, hi) : Q6_V_vzero();
                HVX_VectorPair a = Q6_W_vshuff_VVR(p[1], p[0], -1), b = Q6_W_vshuff_VVR(p[3], p[2], -1);
                HVX_VectorPair l = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2), h = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
                vstu(d + v * 512, Q6_V_lo_W(l)); vstu(d + v * 512 + 128, Q6_V_hi_W(l));
                vstu(d + v * 512 + 256, Q6_V_lo_W(h)); vstu(d + v * 512 + 384, Q6_V_hi_W(h));
            }
            continue;
        }
        if (x->Cs == 1) {
            for (int v = 0; v < nv; v++) vst(o + v * 128, q8v(x->src + (size_t)r * W + v * 128, inv, half, lo, hi));
            continue;
        }
        for (int v = 0; v < nv; v++) {
            HVX_Vector p[4];
            for (int c = 0; c < 4; c++)
                p[c] = c < x->C ? q8v(x->src + ((size_t)c * x->rows + r) * W + v * 128, inv, half, lo, hi) : Q6_V_vzero();
            HVX_VectorPair a = Q6_W_vshuff_VVR(p[1], p[0], -1), b = Q6_W_vshuff_VVR(p[3], p[2], -1);
            HVX_VectorPair l = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2), h = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
            vst(o + v * 512, Q6_V_lo_W(l)); vst(o + v * 512 + 128, Q6_V_hi_W(l));
            vst(o + v * 512 + 256, Q6_V_lo_W(h)); vst(o + v * 512 + 384, Q6_V_hi_W(h));
        }
    }
}

static int q8_in(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[1], H = op->ip[2], W = op->ip[3], p = op->ip[4], Cs = op->ip[5], Wp = W + 2 * p;
    if (Cs != 1 && Cs != 4) return AEE_EBADPARM;
    uint8_t *V = g_vtcm;
    const int R = 32;
    const uint32_t ostr = al((uint32_t)((W + 127) / 128) * 128 * Cs, 128);
    float *src = (float *)V;
    uint8_t *ost = V + al((uint32_t)C * R * W * 4 + 512, 2048);
    if (al((uint32_t)C * R * W * 4 + 512, 2048) + (uint32_t)R * ostr > g_vtcm_size) return 0x70000024;
    const float *x = (const float *)(base + op->in0);
    uint8_t *Y = q8a(base, op->out0, op->n2);
    if (op->n2) q8_zero_border(Y, H, W, p, Cs);
    const uint32_t sb = al((uint32_t)C * R * W * 4 + 512, 2048), obb = al((uint32_t)R * ostr, 2048);
    if ((g_q8x & 0x4000000u) && 2 * (sb + obb) <= g_vtcm_size) {
        /* option bit 26: double-buffered (load of block i + 1 under the convert of block i) */
        float *sr[2] = {(float *)V, (float *)(V + sb)};
        uint8_t *os[2] = {V + 2 * sb, V + 2 * sb + obb};
        const int nb = (H + R - 1) / R;
        int ldi[2] = {-1, -1};
#define IN_LOAD(i_) do { const int r0_ = (i_) * R, Rb_ = H - r0_ < R ? H - r0_ : R; \
            for (int c = 0; c < C; c++) ldi[(i_) & 1] = mbh_dma_1d(sr[(i_) & 1] + (size_t)c * Rb_ * W, x + ((size_t)c * H + r0_) * W, (uint32_t)Rb_ * W * 4); } while (0)
        IN_LOAD(0);
        for (int i = 0; i < nb; i++) {
            const int r0 = i * R, Rb = H - r0 < R ? H - r0 : R;
            mbh_dma_wait(ldi[i & 1]);                 /* also covers the output DMAs of block i - 2 (issued before it) */
            if (i + 1 < nb) IN_LOAD(i + 1);
            in_ctx ic = {.src = sr[i & 1], .ost = os[i & 1], .rows = Rb, .C = C, .Cs = Cs, .W = W, .ostr = (int)ostr, .inv = op->fp[0]};
            const int indir = (g_q8v & Q8V_INDIR) && op->n2 && !(W & 127);
            if (indir) { ic.yd = Y + ((size_t)(r0 + p) * Wp + p) * Cs; ic.ydstr = Wp * Cs; }
            atomic_init(&ic.next, 0);
            mbh_parallel(in_task, &ic, mbh_nworkers());
            if (!indir)
            for (int r = 0; r < Rb; r++)
                mbh_dma_1d(Y + ((size_t)(r0 + r + p) * Wp + p) * Cs, os[i & 1] + (size_t)r * ostr, (uint32_t)W * Cs);
        }
#undef IN_LOAD
        mbh_dma_drain();
        return 0;
    }
    int odma = -1;
    for (int r0 = 0; r0 < H; r0 += R) {
        const int Rb = H - r0 < R ? H - r0 : R;
        if (odma >= 0) mbh_dma_wait(odma);
        int ld = -1;
        for (int c = 0; c < C; c++) ld = mbh_dma_1d(src + (size_t)c * Rb * W, x + ((size_t)c * H + r0) * W, (uint32_t)Rb * W * 4);
        mbh_dma_wait(ld);
        in_ctx ic = {.src = src, .ost = ost, .rows = Rb, .C = C, .Cs = Cs, .W = W, .ostr = (int)ostr, .inv = op->fp[0]};
        atomic_init(&ic.next, 0);
        mbh_parallel(in_task, &ic, mbh_nworkers());
        for (int r = 0; r < Rb; r++)
            odma = mbh_dma_1d(Y + ((size_t)(r0 + r + p) * Wp + p) * Cs, ost + (size_t)r * ostr, (uint32_t)W * Cs);
    }
    mbh_dma_drain();
    return 0;
}

/* ======================= Q8_DCONV: decoder conv, exact int32 accumulators + binary32 epilogue ======================= */
typedef struct {
    const mbh_op *op;
    const uint8_t *xin[2];               /* VTCM input planes [IHp][IWp][C] */
    uint8_t *tiles[2];                   /* [nrt][kt][2048] per plane */
    const uint8_t *zero;
    const uint8_t *acc[2];               /* exact tiles [nrt][nct][4][2048] per plane */
    const float *sA, *bias, *Gc;         /* VTCM */
    uint8_t *ost[2];                     /* lo / hi output rows [rows][N] */
    uint8_t *otl;                        /* u16 output byte tiles [nrt][nct][2][2048] */
    int M, nrt, ngroups, nplanes;
    float inv;
    const uint8_t *cls;                  /* Q8V_DCLS: goal border class per output row m (NULL: computed per row) */
    atomic_int next;
} dc_ctx;

static void dc_pack(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dc_ctx *x = vc;
    const mbh_op *op = x->op;
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], KW = op->ip[7], P = op->ip[8];
    const int OW = op->ip[10], kt = op->ip[13], IWp = IW + 2 * pin, L = KW * C, rowb = IWp * C;
    const int nunit = x->ngroups * x->nplanes;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= nunit) break;
        const int pl = u / x->ngroups, g = u % x->ngroups;
        const uint8_t *rp[4];
        int z[4];
        for (int i = 0; i < 4; i++) {
            const int m = 4 * g + i;
            z[i] = m >= x->M;
            const int oy = m / OW, ox = m % OW;
            rp[i] = z[i] ? x->zero : x->xin[pl] + (size_t)(oy - P + pin) * rowb + (size_t)(ox - P + pin) * C;
        }
        uint8_t *tb = x->tiles[pl] + (size_t)(g >> 4) * kt * TILE + (g & 15) * 128;
        if ((g_q8v & Q8V_DCAL) && !(L & 127) && !(rowb & 127) && !(C & 127) && !((uintptr_t)x->xin[pl] & 127)) {
            /* aligned loads (every row pointer and offset is a multiple of 128 here), 2 interleaves per step */
            for (int kh = 0; kh < KH; kh++) {
                const size_t ko = (size_t)kh * rowb;
                const uint8_t *q0 = rp[0] + (z[0] ? 0 : ko), *q1 = rp[1] + (z[1] ? 0 : ko), *q2 = rp[2] + (z[2] ? 0 : ko), *q3 = rp[3] + (z[3] ? 0 : ko);
                const int s0 = z[0] ? 0 : 1, s1 = z[1] ? 0 : 1, s2 = z[2] ? 0 : 1, s3 = z[3] ? 0 : 1;
                uint8_t *t = tb + (size_t)kh * (L >> 5) * TILE;
                for (int j = 0; j < L; j += 128) {
                    HVX_Vector o[4];
                    il4(vld(q0 + s0 * j), vld(q1 + s1 * j), vld(q2 + s2 * j), vld(q3 + s3 * j), o);
                    uint8_t *tt = t + (size_t)(j >> 5) * TILE;
                    vst(tt, o[0]); vst(tt + TILE, o[1]); vst(tt + 2 * TILE, o[2]); vst(tt + 3 * TILE, o[3]);
                }
            }
            continue;
        }
        for (int kh = 0; kh < KH; kh++) {
            const size_t ko = (size_t)kh * rowb;
            for (int j = 0; j < L; j += 128) {
                HVX_Vector o[4];
                il4(vldu(rp[0] + (z[0] ? 0 : ko + j)), vldu(rp[1] + (z[1] ? 0 : ko + j)), vldu(rp[2] + (z[2] ? 0 : ko + j)),
                    vldu(rp[3] + (z[3] ? 0 : ko + j)), o);
                const int nv = (L - j) >= 128 ? 4 : (L - j) >> 5;
                for (int q = 0; q < nv; q++) vst(tb + (size_t)(kh * (L >> 5) + (j >> 5) + q) * TILE, o[q]);
            }
        }
    }
}

/* int32 accumulators of rows 4g..4g+3, column tile c: a[i] = row 4g+i (32 lanes) */
static inline void dc_accs(const uint8_t *T, int nct, int g, int c, HVX_Vector a[4])
{
    const uint8_t *p = T + ((size_t)(g >> 4) * nct + c) * 4 * TILE + (g & 15) * 128;
    HVX_VectorPair l16 = Q6_W_vshuff_VVR(vld(p + TILE), vld(p), -1);
    HVX_VectorPair h16 = Q6_W_vshuff_VVR(vld(p + 3 * TILE), vld(p + 2 * TILE), -1);
    HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(h16), Q6_V_lo_W(l16), -2);
    HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(h16), Q6_V_hi_W(l16), -2);
    a[0] = Q6_V_lo_W(w01); a[1] = Q6_V_hi_W(w01); a[2] = Q6_V_lo_W(w23); a[3] = Q6_V_hi_W(w23);
}

static void dc_epi(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dc_ctx *x = vc;
    const mbh_op *op = x->op;
    const int OH = op->ip[9], OW = op->ip[10], N = op->ip[11], nct = N >> 5, goal = op->ip[14];
    const HVX_Vector inv = Q6_V_vsplat_R(*(const int32_t *)&x->inv), half = Q6_V_vsplat_R(0x3f000000),
                     zf = Q6_V_vzero(), c256 = Q6_V_vsplat_R(0x43800000), cmax = Q6_V_vsplat_R(0x477fff00);  /* 256, 65535 */
    const int nunit = x->ngroups * nct;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= nunit) break;
        const int g = u / nct, c = u % nct;
        HVX_Vector al_[4], ah_[4], q[4];
        dc_accs(x->acc[0], nct, g, c, al_);
        if (x->nplanes == 2) dc_accs(x->acc[1], nct, g, c, ah_);
        const HVX_Vector sA = vld(x->sA + c * 32);
        for (int i = 0; i < 4; i++) {
            const int m = 4 * g + i;
            HVX_Vector y;
            if (x->nplanes == 2) {
                HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ah_[i]), c256);
                t = Q6_Vsf_vadd_VsfVsf(t, Q6_Vsf_equals_Vw(al_[i]));
                t = Q6_Vsf_vmpy_VsfVsf(t, sA);
                y = Q6_Vsf_vadd_VsfVsf(t, vld(x->bias + c * 32));
            } else {
                y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(al_[i]), sA);
                const float *b = x->bias + c * 32;
                if (goal && x->cls) b = x->Gc + x->cls[m] * N + c * 32;
                else if (goal) {
                    const int mm = m < x->M ? m : 0, oy = mm / OW, ox = mm % OW;
                    const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
                    b = x->Gc + cls * N + c * 32;
                }
                y = Q6_Vsf_vadd_VsfVsf(y, vld(b));
            }
            /* ReLU, u16 = min(65535, trunc(y inv + 0.5)) */
            HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmax_VsfVsf(y, zf), inv);
            t = Q6_Vsf_vadd_VsfVsf(t, half);
            t = Q6_Vsf_vmin_VsfVsf(t, cmax);
            q[i] = Q6_Vw_equals_Vsf(t);
        }
        /* rows m..m+3 x 32 cols of u16 -> lo / hi byte tiles (64 x 32 row-major, as an HMX output tile) */
        const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q[1], q[0]), h23 = Q6_Vh_vpacke_VwVw(q[3], q[2]);
        uint8_t *ot = x->otl + ((size_t)(g >> 4) * nct + c) * 2 * TILE + (g & 15) * 128;
        vst(ot, Q6_Vb_vpacke_VhVh(h23, h01));
        vst(ot + TILE, Q6_Vb_vpacko_VhVh(h23, h01));
    }
}

static void dc_asm(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dc_ctx *x = vc;
    const int N = x->op->ip[11], nct = N >> 5;
    for (;;) {
        const int u = atomic_fetch_add(&x->next, 1);
        if (u >= 2 * x->ngroups) break;
        const int pl = u / x->ngroups, g = u % x->ngroups;
        asm_u8(x->otl, nct, 2, pl, g, x->ost[pl] + (size_t)g * 4 * N, N);
    }
}

static int q8_dconv(const mbh_op *op, uint8_t *base)
{
    if (g_q8cur) g_q8cur[15] = mbh_qt();           /* entry stamp (per-op stats: pro = entry -> pack) */
    const int in16 = op->ip[1], IH = op->ip[2], IW = op->ip[3], C = op->ip[4], pin = op->ip[5];
    const int OH = op->ip[9], OW = op->ip[10], N = op->ip[11], kt = op->ip[13], goal = op->ip[14];
    const int nct = N >> 5, M = OH * OW, nrt = (M + 63) >> 6, np = in16 ? 2 : 1;
    const int IHp = IH + 2 * pin, IWp = IW + 2 * pin;
    if ((N & 31) || (C & 31)) return AEE_EBADPARM;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t xb = (uint32_t)IHp * IWp * C;
    uint8_t *xin[2] = {NULL, NULL}, *tl[2] = {NULL, NULL}, *acc[2] = {NULL, NULL};
    for (int p = 0; p < np; p++) { xin[p] = V + off; off = al(off + xb + 256, 2048); }
    for (int p = 0; p < np; p++) { tl[p] = V + off; off = al(off + (uint32_t)nrt * kt * TILE, 2048); }
    for (int p = 0; p < np; p++) { acc[p] = V + off; off = al(off + (uint32_t)nrt * nct * 4 * TILE, 2048); }
    uint8_t *zero = V + off; off = al(off + 512, 128);
    float *cs = (float *)(V + off);
    const uint32_t csb = goal ? (uint32_t)N * (1 + 9 + 27) * 4 : (uint32_t)N * 2 * 4;
    off = al(off + csb, 128);
    float *Gc = (float *)(V + off); off = al(off + (uint32_t)9 * N * 4, 128);
    uint8_t *bk = V + off; off = al(off + 4 * BANK, 256);
    uint8_t *ost[2];
    ost[0] = V + off; off = al(off + (uint32_t)nrt * 64 * N + 256, 2048);
    ost[1] = V + off; off = al(off + (uint32_t)nrt * 64 * N + 256, 2048);
    uint8_t *otl = V + off; off = al(off + (uint32_t)nrt * nct * 2 * TILE, 2048);
    float *gv = (float *)(V + off); off = al(off + 128, 128);
    /* weights: streamed per column tile, double buffered */
    const uint32_t wct = (uint32_t)kt * WT8;
    uint8_t *Wb[2];
    Wb[0] = V + off; off = al(off + wct, 2048);
    Wb[1] = V + off; off = al(off + wct, 2048);
    if (off > g_vtcm_size) return 0x70000025;
    /* inputs first: an arena-resident input may lie anywhere above xin (the host reserves nothing for this op), so it
     * is copied before any other VTCM buffer is written */
    int ld = -1;
    for (int p = 0; p < np; p++) ld = mbh_dma_1d(xin[p], p ? q8a(base, op->in1, op->n1) : q8a(base, op->in0, op->n0), xb);
    if (op->n0 || op->n1) mbh_dma_wait(ld);
    memset(zero, 0, 512);
    /* exact readout banks: E = 24, 16, 8, 0, ib = 0 */
    for (int q = 0; q < 4; q++) {
        int32_t *b = (int32_t *)(bk + q * BANK);
        for (int j = 0; j < 32; j++) { b[j] = (24 - 8 * q) << 10; b[32 + j] = 0; }
    }
    ld = mbh_dma_1d(cs, base + op->cs, csb);
    if (goal) ld = mbh_dma_1d(gv, base + op->in2, 12);
    int wl = mbh_dma_1d(Wb[0], base + op->w, wct);
    mbh_dma_wait(ld);
    if (goal) {                          /* G[cls][n] = B + A0 g0 + A1 g1 + A2 g2 (binary32, this order) */
        const float *Bc = cs + N, *Ac = cs + N + 9 * N;
        const HVX_Vector g0 = Q6_V_vsplat_R(*(const int32_t *)&gv[0]), g1 = Q6_V_vsplat_R(*(const int32_t *)&gv[1]),
                         g2 = Q6_V_vsplat_R(*(const int32_t *)&gv[2]);
        for (int cl = 0; cl < 9; cl++)
            for (int n = 0; n < N; n += 32) {
                HVX_Vector v = Q6_Vsf_vadd_VsfVsf(vld(Bc + cl * N + n), Q6_Vsf_vmpy_VsfVsf(vld(Ac + (cl * 3 + 0) * N + n), g0));
                v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(vld(Ac + (cl * 3 + 1) * N + n), g1));
                v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(vld(Ac + (cl * 3 + 2) * N + n), g2));
                vst(Gc + cl * N + n, v);
            }
    }
    dc_ctx dx = {.op = op, .xin = {xin[0], xin[1]}, .tiles = {tl[0], tl[1]}, .zero = zero, .acc = {acc[0], acc[1]},
                 .sA = cs, .bias = cs + N, .Gc = Gc, .ost = {ost[0], ost[1]}, .otl = otl, .M = M, .nrt = nrt, .ngroups = nrt * 16,
                 .nplanes = np, .inv = op->fp[0]};
    atomic_init(&dx.next, 0);
    uint64_t q0 = g_q8cur ? mbh_qt() : 0, qw = 0;
    mbh_parallel(dc_pack, &dx, mbh_nworkers());
    uint64_t q1 = g_q8cur ? mbh_qt() : 0;
    for (int c = 0; c < nct; c++) {
        uint64_t qa = g_q8cur ? mbh_qt() : 0;
        mbh_dma_wait(wl);
        if (g_q8cur) qw += mbh_qt() - qa;
        if (c + 1 < nct) wl = mbh_dma_1d(Wb[(c + 1) & 1], base + op->w + (size_t)(c + 1) * wct, wct);
        for (int p = 0; p < np; p++) hmx_run(tl[p], Wb[c & 1], bk, 0, acc[p], nrt, nct, c, c + 1, kt, 4);
    }
    uint64_t q2 = g_q8cur ? mbh_qt() : 0;
    uint8_t clsb[64 * 32];                /* Q8V_DCLS: the same class as dc_epi's per-row division, once per row */
    if (goal && (g_q8v & Q8V_DCLS) && nrt <= 32) {
        for (int m = 0, oy = 0, ox = 0; m < nrt * 64; m++) {
            const int yy = m < M ? oy : 0, xx = m < M ? ox : 0;
            clsb[m] = (uint8_t)((yy == 0 ? 0 : yy == OH - 1 ? 2 : 1) * 3 + (xx == 0 ? 0 : xx == OW - 1 ? 2 : 1));
            if (++ox == OW) { ox = 0; oy++; }
        }
        dx.cls = clsb;
    }
    dx.ngroups = nrt * 16;
    atomic_init(&dx.next, 0);
    mbh_parallel(dc_epi, &dx, mbh_nworkers());
    atomic_init(&dx.next, 0);
    mbh_parallel(dc_asm, &dx, mbh_nworkers());
    if (g_q8cur) { g_q8cur[1] += q0 - g_q8cur[15]; g_q8cur[13] += q1 - q0; g_q8cur[3] += q2 - q1 - qw; g_q8cur[4] += qw; g_q8cur[6] += mbh_qt() - q2; }
    mbh_dma_1d(base + op->out0, ost[0], (uint32_t)M * N);
    mbh_dma_1d(base + op->out1, ost[1], (uint32_t)M * N);
    mbh_dma_drain();
    return 0;
}

/* ======================= Q8_FC: GEMV on HVX (vrmpy), weights streamed ======================= */
typedef struct {
    const uint32_t *xl, *xh;             /* activations (lo / hi planes) read as words through the DSP cache */
    const uint8_t *wt;                   /* VTCM weight chunk [nbk][K/4][128] */
    int K, nbk;
    HVX_Vector *part;                    /* [nw][nbk][2] partial accumulators */
    int nw;
} fc_ctx;

/* weights stored biased (u = W + 128, uint8), activations as s8 words (x ^ 0x80 = x - 128) in Rt:
 * vrmpy(Vu.ub, Rt.b) sums (W + 128)(x - 128); sum W x = that + 128 colsum(W) + 16384 K - 128 sum x (exact) */
static void fc_task(void *vc, int w, int nw)
{
    fc_ctx *x = vc;
    const int K4 = x->K >> 2, k0 = (int)((int64_t)K4 * w / nw), k1 = (int)((int64_t)K4 * (w + 1) / nw);
    for (int b = 0; b < x->nbk; b++) {
        HVX_Vector al = Q6_V_vzero(), ah = Q6_V_vzero();
        const uint8_t *wp = x->wt + (size_t)b * K4 * 128;
        for (int k = k0; k < k1; k++) {
            const HVX_Vector wv = vld(wp + (size_t)k * 128);
            al = Q6_Vw_vrmpyacc_VwVubRb(al, wv, (int)(x->xl[k] ^ 0x80808080u));
            ah = Q6_Vw_vrmpyacc_VwVubRb(ah, wv, (int)(x->xh[k] ^ 0x80808080u));
        }
        x->part[((size_t)w * x->nbk + b) * 2] = al;
        x->part[((size_t)w * x->nbk + b) * 2 + 1] = ah;
    }
}

static int q8_fc(const mbh_op *op, uint8_t *base)
{
    const int K = op->ip[1], N = op->ip[2], Np = op->ip[3], mode = op->ip[4], nb = Np >> 5;
    const uint32_t bw = (uint32_t)K * 32;                       /* bytes per 32-output block */
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    float *cs = (float *)(V + off); off = al(off + (uint32_t)Np * 12, 128);      /* sA | b | corr (int32) */
    uint8_t *xv = V + off; off = al(off + 2 * al((uint32_t)K, 128), 128);
    HVX_Vector *part = (HVX_Vector *)(V + off); off = al(off + MBH_MAXW * 8 * 2 * 128, 128);
    uint8_t *ob = V + off; off = al(off + al((uint32_t)Np, 128) * 4 + 256, 128);
    uint8_t *o8 = V + off; off = al(off + 2 * al((uint32_t)Np, 128) + 256, 128);
    int nbk = (int)((2u << 20) / bw);                          /* blocks per chunk (~2 MB) */
    if (nbk < 1) nbk = 1;
    if (nbk > 8) nbk = 8;
    if (nbk > nb) nbk = nb;
    uint8_t *Wb[2];
    Wb[0] = V + off; off = al(off + (uint32_t)nbk * bw, 2048);
    Wb[1] = V + off; off = al(off + (uint32_t)nbk * bw, 2048);
    if (off > g_vtcm_size || K % 4) return 0x70000026;
    const uint32_t *xl = (const uint32_t *)(base + op->in0), *xh = (const uint32_t *)(base + op->in1);
    mbh_inval(xl, (uint32_t)K);
    mbh_inval(xh, (uint32_t)K);
    mbh_dma_1d(xv, base + op->in0, (uint32_t)K);
    mbh_dma_1d(xv + al((uint32_t)K, 128), base + op->in1, (uint32_t)K);
    int ld = mbh_dma_1d(cs, base + op->cs, (uint32_t)Np * 12);
    const int nch = (nb + nbk - 1) / nbk;
    int wl = mbh_dma_1d(Wb[0], base + op->w, (uint32_t)(nbk < nb ? nbk : nb) * bw);
    mbh_dma_wait(ld);
    int32_t sx[2];                       /* sum of the activation bytes per plane */
    for (int p = 0; p < 2; p++) {
        HVX_Vector a = Q6_V_vzero();
        const uint8_t *q = xv + p * al((uint32_t)K, 128);
        for (int k = 0; k < K; k += 128) a = Q6_Vuw_vrmpyacc_VuwVubRub(a, vld(q + k), 0x01010101);
        int32_t t[32] __attribute__((aligned(128)));
        vst(t, a);
        int32_t sum = 0;
        for (int j = 0; j < 32; j++) sum += t[j];
        sx[p] = sum;
    }
    const HVX_Vector sxl = Q6_V_vsplat_R(sx[0] << 7), sxh = Q6_V_vsplat_R(sx[1] << 7);
    const int nw = mbh_nworkers();
    const HVX_Vector c256 = Q6_V_vsplat_R(0x43800000), half = Q6_V_vsplat_R(0x3f000000), zf = Q6_V_vzero(),
                     cmax = Q6_V_vsplat_R(0x477fff00), inv = Q6_V_vsplat_R(*(const int32_t *)&op->fp[0]);
    for (int ch = 0; ch < nch; ch++) {
        const int b0 = ch * nbk, nbc = nb - b0 < nbk ? nb - b0 : nbk;
        mbh_dma_wait(wl);
        if (ch + 1 < nch) {
            const int b1 = b0 + nbk, n1 = nb - b1 < nbk ? nb - b1 : nbk;
            wl = mbh_dma_1d(Wb[(ch + 1) & 1], base + op->w + (size_t)b1 * bw, (uint32_t)n1 * bw);
        }
        fc_ctx fx = {.xl = xl, .xh = xh, .wt = Wb[ch & 1], .K = K, .nbk = nbc, .part = part, .nw = nw};
        mbh_parallel(fc_task, &fx, nw);
        for (int b = 0; b < nbc; b++) {
            const int n0 = (b0 + b) * 32;
            const HVX_Vector corr = vld(cs + 2 * Np + n0);
            HVX_Vector al = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(part[b * 2], corr), sxl);
            HVX_Vector ah = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(part[b * 2 + 1], corr), sxh);
            for (int t = 1; t < nw; t++) {
                al = Q6_Vw_vadd_VwVw(al, part[((size_t)t * nbc + b) * 2]);
                ah = Q6_Vw_vadd_VwVw(ah, part[((size_t)t * nbc + b) * 2 + 1]);
            }
            HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ah), c256);
            t = Q6_Vsf_vadd_VsfVsf(t, Q6_Vsf_equals_Vw(al));
            t = Q6_Vsf_vmpy_VsfVsf(t, vld(cs + n0));
            HVX_Vector y = Q6_Vsf_vadd_VsfVsf(t, vld(cs + Np + n0));
            if (mode == 1) { vst(ob + (size_t)n0 * 4, y); continue; }
            HVX_Vector u = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmax_VsfVsf(y, zf), inv);
            u = Q6_Vsf_vadd_VsfVsf(u, half);
            u = Q6_Vsf_vmin_VsfVsf(u, cmax);
            vst(ob + (size_t)n0 * 4, Q6_Vw_equals_Vsf(u));
        }
    }
    if (mode == 1) mbh_dma_1d(base + op->out0, ob, (uint32_t)N * 4);
    else {                               /* u16 words -> lo / hi byte planes (natural order) */
        const int nv = (Np + 127) / 128;
        for (int v = 0; v < nv; v++) {
            const uint8_t *q = ob + (size_t)v * 512;
            const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(vld(q + 128), vld(q)), h23 = Q6_Vh_vpacke_VwVw(vld(q + 384), vld(q + 256));
            vst(o8 + v * 128, Q6_Vb_vpacke_VhVh(h23, h01));
            vst(o8 + al((uint32_t)Np, 128) + v * 128, Q6_Vb_vpacko_VhVh(h23, h01));
        }
        mbh_dma_1d(base + op->out0, o8, (uint32_t)N);
        mbh_dma_1d(base + op->out1, o8 + al((uint32_t)Np, 128), (uint32_t)N);
    }
    mbh_dma_drain();
    return 0;
}

int mbh_cnn(const mbh_op *op, uint8_t *base);                     /* q8 subkinds >= 32: VTCM-resident CNN kinds (mbhtp_cnn.c) */
static int q8_dispatch(const mbh_op *op, uint8_t *base)
{
    if (op->ip[0] >= 32) return mbh_cnn(op, base);
    switch (op->ip[0]) {
    case 1: return q8_in(op, base);
    case 2: return q8_conv(op, base);
    case 3: return q8_pool(op, base);
    case 4: return q8_dconv(op, base);
    case 5: return q8_fc(op, base);
    }
    return AEE_EUNSUPPORTED;
}
int mbh_q8(const mbh_op *op, uint8_t *base)
{
    if (op->ip[0] >= 32) return mbh_cnn(op, base);   /* CNN kinds: own fields, none of the ViPlanner options below */
    uint64_t *st = g_q8op[((uintptr_t)op / sizeof(mbh_op)) & 63];
    g_q8x = op->flags >> 4;
    memcpy(&g_q8v, &op->fp[7], 4);
    g_q8seq++;
    if (g_q8v & Q8V_L2P) {             /* next two table entries + their plan-cache slots (DDR: a cold line costs ~0.3 us) */
        Q6_l2fetch_AR((void *)(op + 1), (128u << 16) | (128u << 8) | 4u);
        for (int k = 1; k <= 2; k++)
            Q6_l2fetch_AR((void *)&g_cp[((uintptr_t)(op + k) / sizeof(mbh_op)) & 63], (128u << 16) | (128u << 8) | (uint32_t)((sizeof(q8cp) + 255) / 128));
        Q6_l2fetch_AR((void *)&g_xpk, (128u << 16) | (128u << 8) | 1u);
        Q6_l2fetch_AR((void *)g_rdone, (128u << 16) | (128u << 8) | 2u);
    }
    g_q8cur = (g_q8x >> 27 & 1) ? st : NULL;   /* option bit 27: per-op stage counters (HTP_Q8STAT=2) */
    const uint64_t t0 = g_q8cur ? mbh_qt() : 0;
    const uint32_t vs = g_vtcm_size;
    if (op->nt > 0) {
        if ((uint32_t)op->nt + (1u << 20) > vs) return 0x70000027;
        g_vtcm_size = vs - (uint32_t)op->nt;
        g_q8top = g_vtcm + vs;
    }
    const int rc = q8_dispatch(op, base);
    g_vtcm_size = vs;
    if (g_q8cur) { st[0] += mbh_qt() - t0; st[8] = op->w; }
    g_q8cur = NULL;
    return rc;
}
