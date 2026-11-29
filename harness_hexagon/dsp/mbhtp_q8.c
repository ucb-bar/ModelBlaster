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
uint64_t g_q8stat[16];                  /* qtimer ticks: 0 dma-in wait, 1 pack, 2 hmx, 3 assemble+epilogue, 4 dma-out wait,
                                           5 weights wait, 6 calls */

/* ---- probe 30: one 64 x 32 x (32 kt) int8 HMX tile product and up to two output converts ----
 * src = A tile (2048, u8, activation layout) | W tile (1024, s8, weight layout) | bank0 (256) | bank1 (256) |
 *       ctrl0, ctrl1, nconv, kt (u32 each); the same A / W tile is accumulated kt times.
 * dst = nconv x 2048 output byte tiles (row-major 64 x 32). */
int mbh_q8_test(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns)
{
    if (which != 30) return AEE_EBADPARM;
    if (n == 0 && m >= 128 && ns >= 1) {          /* counters (read and reset) */
        memcpy(dst, g_q8stat, sizeof g_q8stat);
        memset(g_q8stat, 0, sizeof g_q8stat);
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
static void hmx_run(const uint8_t *A, const uint8_t *W, const uint8_t *banks, int nbank, uint8_t *C, int nrt, int nct_all,
                    int c0, int c1, int kt, int np)
{
    const uint32_t orng = 0x3Fu << 5;
    for (int c = c0; c < c1; c++) {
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
    __asm__ volatile("syncht\n" ::: "memory");
}

/* tile space -> NHWC rows. u8: tiles [r][c] (64 x 32 bytes) -> rows of nct*32 bytes (stride rs, 128-aligned when
 * nct >= 4, rs = 64 when nct = 2). g = 4-row group (rows 4g..4g+3 of row tile g / 16). */
static inline void asm_u8(const uint8_t *T, int nct, int np, int pl, int g, uint8_t *dst, int rs)
{
    const int rt = g >> 4, gi = g & 15;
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
static inline void asm_i16(const uint8_t *T, int nct, int g, uint8_t *dst, int rs)
{
    const int rt = g >> 4, gi = g & 15;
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
typedef struct {
    const mbh_op *op;
    const uint8_t *slab;                /* VTCM: input rows [nrow][IWp][C] of this block */
    int slab_y0;                        /* padded input row of slab row 0 */
    uint8_t *tiles;                     /* [nrt][kt][2048] */
    uint8_t *stage;                     /* generic pack: [MBp][Kp] row staging */
    const uint8_t *zero;                /* 128-aligned zero row (>= Kp bytes) */
    const uint8_t *otiles;              /* [nrt][nct][np][2048] */
    uint8_t *ost;                       /* NHWC staging of the block rows (u8 or int16) */
    uint8_t *ost8;                      /* u8 rows of the ADD modes */
    const uint8_t *sk;                  /* VTCM skip rows (ADD modes) */
    int oy0, rows, ngroups, nrt;
    atomic_int next;
} cv_ctx;

/* fast pack (C % 32 == 0): per 4-row group, each kernel row's run of KW*C bytes enters the tiles by the 4-row
 * interleave; a group with rows beyond the block reads a zero row */
static void cv_pack_fast(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    cv_ctx *x = vc;
    const mbh_op *op = x->op;
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], KW = op->ip[7], S = op->ip[8], P = op->ip[9];
    const int OW = op->ip[11], kt = op->ip[17], IWp = IW + 2 * pin, L = KW * C, rowb = IWp * C;
    for (;;) {
        const int g = atomic_fetch_add(&x->next, 1);
        if (g >= x->ngroups) break;
        const uint8_t *rp[4];
        for (int i = 0; i < 4; i++) {
            const int m = 4 * g + i;
            if (m >= x->rows) { rp[i] = x->zero; continue; }
            const int oy = x->oy0 + m / OW, ox = m % OW;
            rp[i] = x->slab + (size_t)(oy * S - P + pin - x->slab_y0) * rowb + (size_t)(ox * S - P + pin) * C;
        }
        const int zr0 = rp[0] == x->zero, zr1 = rp[1] == x->zero, zr2 = rp[2] == x->zero, zr3 = rp[3] == x->zero;
        uint8_t *tb = x->tiles + (size_t)(g >> 4) * kt * TILE + (g & 15) * 128;
        for (int kh = 0; kh < KH; kh++) {
            const size_t ko = (size_t)kh * rowb;
            const int kt0 = kh * (L >> 5);
            for (int j = 0; j < L; j += 128) {
                HVX_Vector o[4];
                il4(vldu(rp[0] + (zr0 ? 0 : ko) + (zr0 ? 0 : j)), vldu(rp[1] + (zr1 ? 0 : ko + j)),
                    vldu(rp[2] + (zr2 ? 0 : ko + j)), vldu(rp[3] + (zr3 ? 0 : ko + j)), o);
                const int nv = (L - j) >= 128 ? 4 : (L - j) >> 5;
                for (int q = 0; q < nv; q++) vst(tb + (size_t)(kt0 + (j >> 5) + q) * TILE, o[q]);
            }
        }
    }
}

/* generic pack (stem, small C): rows assembled in staging from KH runs of KW*C bytes (ascending unaligned stores: the
 * tail garbage of a run is overwritten by the next run, the last tail meets zero weights), then interleaved */
static void cv_pack_gen(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    cv_ctx *x = vc;
    const mbh_op *op = x->op;
    const int IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], KW = op->ip[7], S = op->ip[8], P = op->ip[9];
    const int OW = op->ip[11], Kp = op->ip[16], kt = op->ip[17], IWp = IW + 2 * pin, L = KW * C, rowb = IWp * C;
    for (;;) {
        const int g = atomic_fetch_add(&x->next, 1);
        if (g >= x->ngroups) break;
        const int Ks = Kp + 128;                              /* row stride: the last run's tail lands in slack */
        uint8_t *st = x->stage + (size_t)g * 4 * Ks;
        for (int i = 0; i < 4; i++) {
            const int m = 4 * g + i;
            uint8_t *d = st + (size_t)i * Ks;
            if (m >= x->rows) { for (int k = 0; k < Kp; k += 128) vstu(d + k, Q6_V_vzero()); continue; }
            const int oy = x->oy0 + m / OW, ox = m % OW;
            const uint8_t *s = x->slab + (size_t)(oy * S - P + pin - x->slab_y0) * rowb + (size_t)(ox * S - P + pin) * C;
            for (int kh = 0; kh < KH; kh++)
                for (int j = 0; j < L; j += 128) vstu(d + kh * L + j, vldu(s + (size_t)kh * rowb + j));
        }
        uint8_t *tb = x->tiles + (size_t)(g >> 4) * kt * TILE + (g & 15) * 128;
        for (int k = 0; k < Kp; k += 128) {
            HVX_Vector o[4];
            il4(vldu(st + k), vldu(st + Ks + k), vldu(st + 2 * Ks + k), vldu(st + 3 * Ks + k), o);
            const int nv = (Kp - k) >= 128 ? 4 : (Kp - k) >> 5;
            for (int q = 0; q < nv; q++) vst(tb + (size_t)((k >> 5) + q) * TILE, o[q]);
        }
    }
}

/* output: tiles -> NHWC staging (u8 / int16); ADD modes: + residual, ReLU, uint8 */
static void cv_out(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    cv_ctx *x = vc;
    const mbh_op *op = x->op;
    const int mode = op->ip[1], N = op->ip[12], nct = N >> 5, R = op->ip[20], q = op->ip[21];
    const int rs = mode == 0 ? N : 2 * N;
    const int RR = (R << 16) | (R & 0xffff), pre = 15 - q;
    const HVX_Vector rnd = Q6_Vh_vsplat_R(1 << (KV - 1));
    for (;;) {
        const int g = atomic_fetch_add(&x->next, 1);
        if (g >= x->ngroups) break;
        uint8_t *d = x->ost + (size_t)g * 4 * rs;
        if (mode == 0) { asm_u8(x->otiles, nct, 1, 0, g, d, rs); continue; }
        asm_i16(x->otiles, nct, g, d, rs);
        if (mode == 1) continue;
        /* rows 4g..4g+3: int16 vm (staging) + residual -> u8 */
        for (int i = 0; i < 4; i++) {
            const int m = 4 * g + i;
            if (m >= x->rows) break;
            const int16_t *vm = (const int16_t *)(d + (size_t)i * rs);
            uint8_t *o8 = x->ost8 + (size_t)m * N;
            for (int c = 0; c < N; c += 128) {
                HVX_Vector v0 = vld(vm + c), v1 = vld(vm + c + 64), s0, s1;
                if (mode == 2) {                                   /* identity: u8 x -> sat16((x R + 2^(q-1)) >> q) */
                    const HVX_Vector sx = vldu(x->sk + (size_t)m * N + c);
                    HVX_VectorPair xw = Q6_W_vshuff_VVR(Q6_V_vzero(), sx, -1);  /* zero-extended u16, natural order */
                    HVX_Vector x0 = Q6_Vh_vasl_VhR(Q6_V_lo_W(xw), pre), x1 = Q6_Vh_vasl_VhR(Q6_V_hi_W(xw), pre);
                    s0 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x0, RR);
                    s1 = Q6_Vh_vmpy_VhRh_s1_rnd_sat(x1, RR);
                } else {
                    const int16_t *sv = (const int16_t *)(x->sk + (size_t)m * 2 * N);
                    s0 = vldu(sv + c); s1 = vldu(sv + c + 64);
                }
                HVX_Vector t0 = Q6_Vh_vadd_VhVh_sat(v0, s0), t1 = Q6_Vh_vadd_VhVh_sat(v1, s1);
                t0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t0, rnd), KV);
                t1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(t1, rnd), KV);
                vstu(o8 + c, Q6_Vub_vpack_VhVh_sat(t1, t0));
            }
        }
    }
}

static int q8_conv(const mbh_op *op, uint8_t *base)
{
    const int mode = op->ip[1], IW = op->ip[3], C = op->ip[4], pin = op->ip[5], KH = op->ip[6], S = op->ip[8], P = op->ip[9];
    const int OH = op->ip[10], OW = op->ip[11], N = op->ip[12], opitch = op->ip[13], ocoff = op->ip[14], opad = op->ip[15];
    const int Kp = op->ip[16], kt = op->ip[17], spitch = op->ip[18], spad = op->ip[19];
    const int nct = N >> 5, np = mode == 0 ? 1 : 2, nbank = np, IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    const int fast = (C & 31) == 0, rsb = mode == 0 ? N : 2 * N;
    if ((N & 31) || (nct > 2 && (nct & 3)) || nct == 1 || (mode && (nct & 1))) return AEE_EBADPARM;
    const uint8_t *X = base + op->in0, *Sk = base + op->in1;
    uint8_t *Y = base + op->out0;
    /* ---- VTCM plan ---- */
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t wb = (uint32_t)nct * kt * WT8, bb = (uint32_t)nct * nbank * BANK;
    uint8_t *Wv = V + off; off = al(off + wb, 2048);
    uint8_t *Bv = V + off; off = al(off + bb, 256);
    uint8_t *zero = V + off; off = al(off + (uint32_t)(Kp > IWp * C ? Kp : 128) + 256, 128);
    int R = 1280 / OW;
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    uint32_t need = 0;
    for (;; R--) {
        const int MB = R * OW, nrt = (MB + 63) >> 6, nrow = (R - 1) * S + KH;
        need = al((uint32_t)nrow * IWp * C + 256, 2048) + (uint32_t)nrt * kt * TILE + (uint32_t)nrt * nct * np * TILE +
               al((uint32_t)nrt * 64 * rsb, 128) + (fast ? 0 : (uint32_t)nrt * 64 * (Kp + 128) + 512) +
               (mode >= 2 ? (uint32_t)R * (OW + 2 * spad) * spitch + 512 + (uint32_t)nrt * 64 * N : 0) + 8 * 2048;
        if (off + need <= g_vtcm_size || R == 1) break;
    }
    if (off + need > g_vtcm_size) return AEE_ENOMEMORY;
    const int MBmax = R * OW, nrtmax = (MBmax + 63) >> 6, nrowmax = (R - 1) * S + KH;
    uint8_t *slab = V + off; off = al(off + (uint32_t)nrowmax * IWp * C + 256, 2048);
    uint8_t *tiles = V + off; off = al(off + (uint32_t)nrtmax * kt * TILE, 2048);
    uint8_t *otiles = V + off; off = al(off + (uint32_t)nrtmax * nct * np * TILE, 2048);
    uint8_t *ost = V + off; off = al(off + (uint32_t)nrtmax * 64 * rsb, 2048);
    uint8_t *stage = NULL, *skv = NULL, *ost8 = NULL;
    if (!fast) { stage = V + off; off = al(off + (uint32_t)nrtmax * 64 * (Kp + 128) + 512, 2048); }
    if (mode >= 2) {
        skv = V + off; off = al(off + (uint32_t)R * (OW + 2 * spad) * spitch + 512, 2048);
        ost8 = V + off; off = al(off + (uint32_t)nrtmax * 64 * N, 2048);
    }
    memset(zero, 0, (size_t)(Kp > IWp * C ? Kp : 128) + 256);
    uint64_t t0 = mbh_qt();
    mbh_dma_1d(Bv, base + op->bank, bb);
    mbh_dma_wait(mbh_dma_1d(Wv, base + op->w, wb));
    g_q8stat[5] += mbh_qt() - t0;
    g_q8stat[6]++;
    const int nw = mbh_nworkers();
    int odma = -1;
    for (int oy0 = 0; oy0 < OH; oy0 += R) {
        const int Rb = OH - oy0 < R ? OH - oy0 : R, rows = Rb * OW, nrt = (rows + 63) >> 6;
        const int y0 = oy0 * S - P + pin, nrow = (Rb - 1) * S + KH;
        uint64_t ta = mbh_qt();
        if (odma >= 0) mbh_dma_wait(odma);                         /* staging of the previous block drained */
        int ld = mbh_dma_1d(slab, X + (size_t)y0 * IWp * C, (uint32_t)nrow * IWp * C);
        if (mode >= 2) {
            const uint32_t sp = (uint32_t)(OW + 2 * spad) * spitch;
            if (mode == 2) ld = mbh_dma_2d(skv, Sk + ((size_t)(oy0 + spad) * (OW + 2 * spad) + spad) * spitch, (uint32_t)OW * spitch,
                                           (uint32_t)Rb, (uint32_t)OW * spitch, sp);
            else ld = mbh_dma_1d(skv, Sk + (size_t)oy0 * OW * spitch, (uint32_t)Rb * OW * spitch);
        }
        mbh_dma_wait(ld);
        uint64_t tb = mbh_qt();
        g_q8stat[0] += tb - ta;
        cv_ctx cx = {.op = op, .slab = slab, .slab_y0 = y0, .tiles = tiles, .stage = stage, .zero = zero, .otiles = otiles,
                     .ost = ost, .ost8 = ost8, .sk = skv, .oy0 = oy0, .rows = rows, .ngroups = nrt * 16, .nrt = nrt};
        atomic_init(&cx.next, 0);
        mbh_parallel(fast ? cv_pack_fast : cv_pack_gen, &cx, nw);
        uint64_t tc = mbh_qt();
        g_q8stat[1] += tc - tb;
        hmx_run(tiles, Wv, Bv, nbank, otiles, nrt, nct, 0, nct, kt, np);
        uint64_t td = mbh_qt();
        g_q8stat[2] += td - tc;
        cx.ngroups = (rows + 3) >> 2;
        atomic_init(&cx.next, 0);
        mbh_parallel(cv_out, &cx, nw);
        uint64_t te = mbh_qt();
        g_q8stat[3] += te - td;
        /* NHWC rows -> output tensor (interior of the padded layout; channel slice for the concat) */
        const uint8_t *src = mode >= 2 ? ost8 : ost;
        const int pb = mode == 1 ? 2 * N : N;                       /* bytes per pixel in staging */
        for (int r = 0; r < Rb; r++) {
            uint8_t *dst = Y + ((size_t)(oy0 + r + opad) * OWp + opad) * opitch + ocoff;
            if (pb == opitch) odma = mbh_dma_1d(dst, src + (size_t)r * OW * pb, (uint32_t)OW * pb);
            else odma = mbh_dma_2d(dst, src + (size_t)r * OW * pb, (uint32_t)pb, (uint32_t)OW, (uint32_t)opitch, (uint32_t)pb);
        }
    }
    uint64_t tf = mbh_qt();
    mbh_dma_drain();
    g_q8stat[4] += mbh_qt() - tf;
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
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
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
    atomic_int next;
} in_ctx;

static inline HVX_Vector q8v(const float *x, HVX_Vector inv, HVX_Vector half, HVX_Vector lo, HVX_Vector hi)
{
    HVX_Vector w[4];
    for (int j = 0; j < 4; j++) {
        HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(vldu(x + 32 * j), inv);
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
    if (al((uint32_t)C * R * W * 4 + 512, 2048) + (uint32_t)R * ostr > g_vtcm_size) return AEE_ENOMEMORY;
    const float *x = (const float *)(base + op->in0);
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
            odma = mbh_dma_1d(base + op->out0 + ((size_t)(r0 + r + p) * Wp + p) * Cs, ost + (size_t)r * ostr, (uint32_t)W * Cs);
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
                if (goal) {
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
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    memset(zero, 0, 512);
    /* exact readout banks: E = 24, 16, 8, 0, ib = 0 */
    for (int q = 0; q < 4; q++) {
        int32_t *b = (int32_t *)(bk + q * BANK);
        for (int j = 0; j < 32; j++) { b[j] = (24 - 8 * q) << 10; b[32 + j] = 0; }
    }
    int ld = -1;
    for (int p = 0; p < np; p++) ld = mbh_dma_1d(xin[p], base + (p ? op->in1 : op->in0), xb);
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
    mbh_parallel(dc_pack, &dx, mbh_nworkers());
    for (int c = 0; c < nct; c++) {
        mbh_dma_wait(wl);
        if (c + 1 < nct) wl = mbh_dma_1d(Wb[(c + 1) & 1], base + op->w + (size_t)(c + 1) * wct, wct);
        for (int p = 0; p < np; p++) hmx_run(tl[p], Wb[c & 1], bk, 0, acc[p], nrt, nct, c, c + 1, kt, 4);
    }
    dx.ngroups = nrt * 16;
    atomic_init(&dx.next, 0);
    mbh_parallel(dc_epi, &dx, mbh_nworkers());
    atomic_init(&dx.next, 0);
    mbh_parallel(dc_asm, &dx, mbh_nworkers());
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
    if (off > g_vtcm_size || K % 4) return AEE_ENOMEMORY;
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

int mbh_q8(const mbh_op *op, uint8_t *base)
{
    switch (op->ip[0]) {
    case 1: return q8_in(op, base);
    case 2: return q8_conv(op, base);
    case 3: return q8_pool(op, base);
    case 4: return q8_dconv(op, base);
    case 5: return q8_fc(op, base);
    }
    return AEE_EUNSUPPORTED;
}
