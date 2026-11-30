/* K_LINEAR_DQ_S8 / K_LINEAR3_DQ_S8 / K_LINEAR_DQ_ADD_S8 on the v75 HTP, byte-identical to kern_ref.c.
 *
 * HMX computes the exact int32 accumulator: activations enter as u8 = s8 ^ 0x80, the zero-point term
 * -128 colsum(W) sits in the per-column bias word, and four wrap-mode converts (exponent words 24, 16, 8, 0) read the
 * accumulator out as four byte planes (REPORT.md 12.3). The dequant epilogue runs on HVX in VTCM:
 *
 *   reference   y = (float)((double)acc * ((double)rs * (double)ws)); y += bias; [y = addend + y]; out = (f16)y
 *
 * HVX has no double. The epilogue computes y' = RN(RN(acc) * RN(rs * ws)) with IEEE sf ops; |y' - y_ref| < 4 ulp(y'),
 * so y_ref lies within +-8 representable floats of y' (8 covers a binade crossing). The rest of the reference
 * (fp32 adds, rounding to binary16) is monotonic, so the two ends y' -+ 8 are carried through the same IEEE ops and
 * rounded to binary16: where both ends give the same binary16 value it is the reference's value. Lanes where they
 * differ ("hard" lanes, about 0.2 %) are recomputed with the reference's scalar double arithmetic. acc == 0 gives an
 * exact y' (interval width 0). Only binary16 outputs are taken (fp32 outputs would make every lane hard).
 *
 * Data movement: A rows (int8, row-major) UDMA -> VTCM staging -> HVX pack into 64x32 activation tiles; packed weights
 * (host-packed at prepare, [nt][kt][1024]) resident in VTCM or streamed per panel with double-buffered UDMA; bias banks,
 * scales and biases loaded once; byte planes -> HVX epilogue -> binary16 staging -> 2D UDMA to the output tensors.
 * The executor issues HMX for compute panel j+1 while the HVX workers run the epilogue of panel j. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

#define TILE 2048u
#define WT8 1024u
#define BANK 256u
uint64_t g_lstat[24];   /* 8 i2c stage, 9 i2c rows, 10 quantize only, 11 A-block DMA wait, 12 final out drain */
int g_ldbg;                           /* debug: bit 0 skip the hard-lane check, bit 1 accurate pass only */                  /* debug counters (qtimer): 0 hmx, 1 join wait, 2 pack, 3 rows needing the scalar path, 4 flagged rows,
                                         5 scalar-fix ticks (summed over threads), 6 epilogue ticks (summed), 7 calls */
#define PC_MAX 8                      /* column tiles per compute panel (even) */

static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline HVX_Vector vldu(const void *p) { return *(const HVX_UVector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }

static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }

/* ---- A packing: VTCM staging [MB][Kp] int8 -> tiles [rt][kt][2048], u8 = s8 ^ 0x80 ---- */
typedef struct {
    const uint8_t *raw;
    uint8_t *tiles;
    int Kp, kt, ngroups;                /* row groups of 4 rows */
    atomic_int next;
    int rstride;                        /* staging row stride (bytes) */
} pack_ctx;

static void pack_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pack_ctx *c = vc;
    const HVX_Vector x80 = Q6_V_vsplat_R(0x80808080);
    for (;;) {
        int g = atomic_fetch_add(&c->next, 8);
        if (g >= c->ngroups) break;
        int ge = g + 8 < c->ngroups ? g + 8 : c->ngroups;
        for (; g < ge; g++) {
            const int m = 4 * g, rt = m >> 6, gi = (m & 63) >> 2;
            const int rs_ = c->rstride;
            const uint8_t *r = c->raw + (size_t)m * rs_;
            for (int k = 0; k < c->Kp; k += 128) {
                HVX_Vector r0 = vldu(r + k), r1 = vldu(r + rs_ + k), r2 = vldu(r + 2 * rs_ + k), r3 = vldu(r + 3 * rs_ + k);
                HVX_VectorPair a = Q6_W_vshuff_VVR(r1, r0, -1), b = Q6_W_vshuff_VVR(r3, r2, -1);
                HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2);
                HVX_VectorPair hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
                HVX_Vector o[4] = {Q6_V_lo_W(lo), Q6_V_hi_W(lo), Q6_V_lo_W(hi), Q6_V_hi_W(hi)};
                const int kt0 = k >> 5;
                for (int j = 0; j < 4 && kt0 + j < c->kt; j++)
                    vst(c->tiles + ((size_t)rt * c->kt + kt0 + j) * TILE + gi * 128, Q6_V_vxor_VV(o[j], x80));
            }
        }
    }
}

/* ---- epilogue ---- */
typedef struct {
    const uint8_t *C;                   /* byte planes [rt][pc][4][2048] */
    uint16_t *outs;                     /* binary16 staging [MB][pc*32] */
    const uint16_t *adds;               /* binary16 addend staging [MB][pc*32] (or NULL) */
    const float *rs;                    /* row scales of the block (VTCM) */
    const float *ws, *bs;               /* this panel's 32*pc column scales / biases (VTCM) */
    int pc, nrt, rows, bias, add;
    atomic_int next;
    atomic_uint hard;
} epi_ctx;

static inline int32_t acc_at(const uint8_t *C, int pc, int rt, int c, int r, int n)
{
    const uint8_t *p = C + ((size_t)(rt * pc + c) * 4) * TILE + r * 32 + n;
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[TILE] << 8 | (uint32_t)p[2 * TILE] << 16 | (uint32_t)p[3 * TILE] << 24);
}

/* exact scalar recomputation of one lane (the reference's expression; scalar double is about 25 cycles on v75) */
static uint16_t lane_exact(const epi_ctx *e, int rt, int c, int r, int n, int m)
{
    const int32_t acc = acc_at(e->C, e->pc, rt, c, r, n);
    const int col = c * 32 + n;
    float y = (float)((double)acc * ((double)e->rs[m] * (double)e->ws[col]));
    if (e->bias) y = y + e->bs[col];
    if (e->add) y = mbh_h2f(e->adds[(size_t)m * e->pc * 32 + col]) + y;
    return mbh_f2h(y);
}

/* int32 accumulators of rows 4g..4g+3 of column tiles c and c+1: accs[t][r] */
static inline __attribute__((always_inline)) void group_accs(const epi_ctx *e, int rt, int g, int c, HVX_Vector accs[2][4])
{
    for (int t = 0; t < 2; t++) {
        const uint8_t *p = e->C + ((size_t)(rt * e->pc + c + t) * 4) * TILE + g * 128;
        HVX_VectorPair l16 = Q6_W_vshuff_VVR(vld(p + TILE), vld(p), -1);
        HVX_VectorPair h16 = Q6_W_vshuff_VVR(vld(p + 3 * TILE), vld(p + 2 * TILE), -1);
        HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(h16), Q6_V_lo_W(l16), -2);
        HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(h16), Q6_V_hi_W(l16), -2);
        accs[t][0] = Q6_V_lo_W(w01);
        accs[t][1] = Q6_V_hi_W(w01);
        accs[t][2] = Q6_V_lo_W(w23);
        accs[t][3] = Q6_V_hi_W(w23);
    }
}

/* z = y [+ b] [then a + z], both column tiles, -> binary16 in column order; returns the vcvt (interleaved) halves */
static inline __attribute__((always_inline)) HVX_Vector finish_row(const epi_ctx *e, int m, int c, HVX_Vector z0, HVX_Vector z1,
                                                                   const int bias, const int add, const HVX_Vector *bv)
{
    if (bias) {
        z0 = Q6_Vsf_vadd_VsfVsf(z0, bv[0]);
        z1 = Q6_Vsf_vadd_VsfVsf(z1, bv[1]);
    }
    if (add) {
        HVX_VectorPair aw = Q6_Wsf_vcvt_Vhf(vld(e->adds + (size_t)m * e->pc * 32 + c * 32));
        HVX_VectorPair ac = Q6_W_vshuff_VVR(Q6_V_hi_W(aw), Q6_V_lo_W(aw), -4);   /* widen gives even | odd (probe 3) */
        z0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(ac), z0);
        z1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(ac), z1);
    }
    return Q6_Vhf_vcvt_VsfVsf(z0, z1);           /* out[2j] = z0[j], out[2j+1] = z1[j] (probe 2) */
}

/* Pass 1 over 16 rows (4 groups) x 2 column tiles: y' = RN(RN(acc) RN(rs ws)); the reference's y_ref is within 4
 * representable floats of y' (two or three IEEE roundings of at most 2^-24 relative each, plus the reference's own
 * 0.5 ulp: < 3.5 ulp at the top of a binade, < 4 lower-binade ulps below a power of two). Both ends y' -+ 4 go through
 * the rest of the reference (monotonic); rows with any lane whose ends round to different binary16 values are
 * returned as a bit mask (bit = row within the 16). acc == 0 is exact (width 0). */
static inline __attribute__((always_inline)) uint32_t pass1(const epi_ctx *e, int rt, int g0, int c, const int bias, const int add)
{
    const HVX_Vector zero = Q6_V_vzero(), four = Q6_V_vsplat_R(4);
    const HVX_Vector ws0 = vld(e->ws + c * 32), ws1 = vld(e->ws + c * 32 + 32);
    const HVX_Vector bv[2] = {vld(e->bs + c * 32), vld(e->bs + c * 32 + 32)};
    const float *rsp = e->rs + rt * 64;
    uint16_t *outp = e->outs + c * 32;
    const int ostr = e->pc * 32;
    HVX_Vector flags = zero;
    for (int g = g0; g < g0 + 4; g++) {
        HVX_Vector accs[2][4];
        group_accs(e, rt, g, c, accs);
        /* four rows straight-line so the scheduler interleaves their dependency chains */
        HVX_Vector hl[4], hh[4];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const int m = g * 4 + r;
            const HVX_Vector rsv = Q6_V_vsplat_R(*(const int32_t *)&rsp[m]);
            const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(rsv, ws0), s1 = Q6_Vsf_vmpy_VsfVsf(rsv, ws1);
            const HVX_Vector a0 = accs[0][r], a1 = accs[1][r];
            const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), s0), y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), s1);
            const HVX_Vector d0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a0, zero), zero, four);
            const HVX_Vector d1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a1, zero), zero, four);
            hl[r] = finish_row(e, rt * 64 + m, c, Q6_Vw_vsub_VwVw(y0, d0), Q6_Vw_vsub_VwVw(y1, d1), bias, add, bv);
            hh[r] = finish_row(e, rt * 64 + m, c, Q6_Vw_vadd_VwVw(y0, d0), Q6_Vw_vadd_VwVw(y1, d1), bias, add, bv);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const int bit = (g - g0) * 4 + r;
            flags = Q6_V_vor_VV(flags, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuhVuh(Q6_V_vxor_VV(hl[r], hh[r]), zero), 0x00010001u << bit));
            vst(outp + (size_t)(rt * 64 + g * 4 + r) * ostr, Q6_Vh_vdeal_Vh(hl[r]));
        }
    }
    for (int sh = 64; sh >= 4; sh >>= 1) flags = Q6_V_vor_VV(flags, Q6_V_vror_VR(flags, sh));
    const uint32_t w = (uint32_t)Q6_R_vextract_VR(flags, 0);
    return (w | (w >> 16)) & 0xffffu;
}

/* Pass 2 for one flagged row (both column tiles): y_ref itself. s = rs ws as an exact float pair (Dekker split
 * products), acc s_hi = p + err exactly (TwoProduct), y = RN(p + RN(err + RN(acc s_lo))) and the residual
 * t = RN((p - y) + RN(err + RN(acc s_lo))) ~ P - y with |error| < 2^-21 ulp(y). y_ref = y unless t passes the
 * midpoint +-ulp/2 (then the neighbour); lanes with t within 2^-16 ulp of a midpoint (where the reference's double
 * rounding decides), |acc| > 2^24, or y outside [2^-100, 2^100] are left to the scalar path (returned mask, interleaved
 * vcvt order). */
static inline __attribute__((always_inline)) HVX_Vector pass2_row(const epi_ctx *e, int rt, int g, int r, int c, const int bias,
                                                                  const int add)
{
    HVX_Vector accs[2][4];
    group_accs(e, rt, g, c, accs);
    const int m = rt * 64 + g * 4 + r;
    const HVX_Vector zero = Q6_V_vzero(), mask = Q6_V_vsplat_R(0xfffff000), absm = Q6_V_vsplat_R(0x7fffffff),
                     signm = Q6_V_vsplat_R(0x80000000), one = Q6_V_vsplat_R(1);
    const float rsf = e->rs[m];
    uint32_t u;
    memcpy(&u, &rsf, 4);
    u &= 0xfffff000u;
    float rh;
    memcpy(&rh, &u, 4);
    const float rl = rsf - rh;
    const HVX_Vector rsv = Q6_V_vsplat_R(*(const int32_t *)&rsf), rhv = Q6_V_vsplat_R(*(const int32_t *)&rh),
                     rlv = Q6_V_vsplat_R(*(const int32_t *)&rl);
    const HVX_Vector bv[2] = {vld(e->bs + c * 32), vld(e->bs + c * 32 + 32)};
    HVX_Vector yv[2], hard[2];
    for (int t = 0; t < 2; t++) {
        const HVX_Vector ws = vld(e->ws + c * 32 + 32 * t), a = accs[t][r];
        const HVX_Vector wh = Q6_V_vand_VV(ws, mask), wl = Q6_Vsf_vsub_VsfVsf(ws, wh);
        const HVX_Vector af = Q6_Vsf_equals_Vw(a);
        const HVX_Vector sh = Q6_Vsf_vmpy_VsfVsf(rsv, ws);
        HVX_Vector t1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rhv, wh), sh);
        t1 = Q6_Vsf_vadd_VsfVsf(t1, Q6_Vsf_vmpy_VsfVsf(rhv, wl));
        t1 = Q6_Vsf_vadd_VsfVsf(t1, Q6_Vsf_vmpy_VsfVsf(rlv, wh));
        const HVX_Vector slo = Q6_Vsf_vadd_VsfVsf(t1, Q6_Vsf_vmpy_VsfVsf(rlv, wl));
        const HVX_Vector ah = Q6_V_vand_VV(af, mask), al_ = Q6_Vsf_vsub_VsfVsf(af, ah);
        const HVX_Vector shh = Q6_V_vand_VV(sh, mask), shl = Q6_Vsf_vsub_VsfVsf(sh, shh);
        const HVX_Vector p = Q6_Vsf_vmpy_VsfVsf(af, sh);
        HVX_Vector er = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ah, shh), p);
        er = Q6_Vsf_vadd_VsfVsf(er, Q6_Vsf_vmpy_VsfVsf(ah, shl));
        er = Q6_Vsf_vadd_VsfVsf(er, Q6_Vsf_vmpy_VsfVsf(al_, shh));
        er = Q6_Vsf_vadd_VsfVsf(er, Q6_Vsf_vmpy_VsfVsf(al_, shl));
        const HVX_Vector q = Q6_Vsf_vadd_VsfVsf(er, Q6_Vsf_vmpy_VsfVsf(af, slo));
        const HVX_Vector y = Q6_Vsf_vadd_VsfVsf(p, q);
        const HVX_Vector tr = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(p, y), q);
        /* residual relative to the magnitude of y (positive = away from zero) */
        const HVX_Vector trel = Q6_V_vxor_VV(tr, Q6_V_vand_VV(y, signm));
        const HVX_Vector ay = Q6_V_vand_VV(y, absm);
        const HVX_Vector ex = Q6_V_vand_VV(ay, Q6_V_vsplat_R(0x7f800000));
        const HVX_Vector half = Q6_Vw_vsub_VwVw(ex, Q6_V_vsplat_R(24 << 23));
        const HVX_VectorPred isp2 = Q6_Q_vcmp_eq_VwVw(ay, ex);           /* mantissa 0: the lower neighbour is closer */
        const HVX_Vector halfb = Q6_V_vmux_QVV(isp2, Q6_Vw_vsub_VwVw(half, Q6_V_vsplat_R(1 << 23)), half);
        const HVX_Vector mg = Q6_Vw_vsub_VwVw(half, Q6_V_vsplat_R(16 << 23));
        const HVX_Vector up_hi = Q6_Vsf_vadd_VsfVsf(half, mg), up_lo = Q6_Vsf_vsub_VsfVsf(half, mg);
        const HVX_Vector dn_hi = Q6_Vsf_vadd_VsfVsf(halfb, mg), dn_lo = Q6_Vsf_vsub_VsfVsf(halfb, mg);
        const HVX_Vector ntrel = Q6_V_vxor_VV(trel, signm);
        const HVX_VectorPred up = Q6_Q_vcmp_gt_VsfVsf(trel, up_hi), dn = Q6_Q_vcmp_gt_VsfVsf(ntrel, dn_hi);
        HVX_VectorPred amb = Q6_Q_or_QQ(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(trel, up_lo), Q6_Q_not_Q(up)),
                                        Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(ntrel, dn_lo), Q6_Q_not_Q(dn)));
        /* exceptional lanes */
        amb = Q6_Q_or_QQ(amb, Q6_Q_vcmp_gt_VwVw(Q6_Vw_vabs_Vw(a), Q6_V_vsplat_R(1 << 24)));
        amb = Q6_Q_or_QQ(amb, Q6_Q_vcmp_gt_VwVw(ex, Q6_V_vsplat_R((127 + 100) << 23)));
        amb = Q6_Q_or_QQ(amb, Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((127 - 100) << 23), ex));
        const HVX_VectorPred zacc = Q6_Q_vcmp_eq_VwVw(a, zero);
        amb = Q6_Q_and_QQ(amb, Q6_Q_not_Q(zacc));
        HVX_Vector yr = Q6_V_vmux_QVV(up, Q6_Vw_vadd_VwVw(y, one), y);
        yr = Q6_V_vmux_QVV(dn, Q6_Vw_vsub_VwVw(y, one), yr);
        yr = Q6_V_vmux_QVV(zacc, y, yr);
        yv[t] = yr;
        hard[t] = Q6_V_vand_QR(amb, 0xffffffffu);
    }
    HVX_Vector h = finish_row(e, m, c, yv[0], yv[1], bias, add, bv);
    vst(e->outs + (size_t)m * e->pc * 32 + c * 32, Q6_Vh_vdeal_Vh(h));
    /* hard lanes as halves in vcvt order: word lanes of tile 0 -> even halves, tile 1 -> odd halves */
    HVX_Vector hm = Q6_Vh_vshuffe_VhVh(hard[1], hard[0]);
    return hm;
}

static inline int vany(HVX_Vector v)
{
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0) != 0;
}

static inline __attribute__((always_inline)) void epi_unit(epi_ctx *e, int rt, int g0, int c, uint32_t *hard, uint32_t *nfl, uint32_t *nsc,
                                                          const int bias, const int add)
{
    uint32_t fl = pass1(e, rt, g0, c, bias, add);
    while (fl) {
        const int bit = __builtin_ctz(fl);
        fl &= fl - 1;
        const int g = g0 + (bit >> 2), r = bit & 3, m = rt * 64 + g * 4 + r;
        if (m >= e->rows) continue;
        (*nfl)++;
        HVX_Vector hm = pass2_row(e, rt, g, r, c, bias, add);
        if (!vany(hm)) continue;
        (*nsc)++;
        HVX_Vector buf[1] __attribute__((aligned(128)));
        buf[0] = hm;
        const uint16_t *xv = (const uint16_t *)buf;
        for (int j = 0; j < 64; j++) {
            if (!xv[j]) continue;
            const int t = j & 1, n = j >> 1;
            e->outs[(size_t)m * e->pc * 32 + (c + t) * 32 + n] = lane_exact(e, rt, c + t, g * 4 + r, n, m);
            (*hard)++;
        }
    }
}

static void epi_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    epi_ctx *e = vc;
    const int npair = e->pc / 2, nunits = e->nrt * 4 * npair;   /* unit = 16 rows x 2 column tiles */
    uint32_t hard = 0, nfl = 0, nsc = 0;
    const int v = (e->bias ? 1 : 0) | (e->add ? 2 : 0);
    uint64_t te0 = mbh_qt();
    for (;;) {
        const int u = atomic_fetch_add(&e->next, 1);
        if (u >= nunits) break;
        const int rt = u / (4 * npair), rem = u % (4 * npair), q = rem / npair, c = 2 * (rem % npair);
        if (rt * 64 + q * 16 >= e->rows) continue;
        switch (v) {
        case 0: epi_unit(e, rt, 4 * q, c, &hard, &nfl, &nsc, 0, 0); break;
        case 1: epi_unit(e, rt, 4 * q, c, &hard, &nfl, &nsc, 1, 0); break;
        case 2: epi_unit(e, rt, 4 * q, c, &hard, &nfl, &nsc, 0, 1); break;
        default: epi_unit(e, rt, 4 * q, c, &hard, &nfl, &nsc, 1, 1); break;
        }
    }
    atomic_fetch_add(&e->hard, hard);
    __atomic_fetch_add(&g_lstat[4], nfl, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_lstat[3], nsc, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_lstat[6], mbh_qt() - te0, __ATOMIC_RELAXED);
}

/* ---- HMX: row tiles [0, nrt) x column tiles [0, pc) of a compute panel ---- */
static void hmx_panel(const uint8_t *A, const uint8_t *W, const uint8_t *banks, uint8_t *C, int nrt, int pc, int kt)
{
    const uint32_t keep = mbh_cvt_ctrl(0, 0, 1, 1), last = mbh_cvt_ctrl(0, 0, 1, 0), orng = 0x3Fu << 5;
    for (int c = 0; c < pc; c++) {
        const uint8_t *b0 = W + (size_t)c * kt * WT8, *bk = banks + (size_t)c * 4 * BANK;
        for (int r = 0; r < nrt; r++) {
            const uint8_t *a0 = A + (size_t)r * kt * TILE;
            uint8_t *o = C + ((size_t)(r * pc + c) * 4) * TILE;
            __asm__ volatile("mxclracc\n" ::: "memory");
            for (int k = 0; k < kt; k += 32) {
                int n = kt - k < 32 ? kt - k : 32;
                uint32_t ar = 2048u * n - 1, wr = mbh_wt_range(n * WT8);
                __asm__ volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                                 ::"r"(a0 + (size_t)k * TILE), "r"(ar), "r"(b0 + (size_t)k * WT8), "r"(wr) : "memory");
            }
            for (int q = 0; q < 4; q++) {
                mbh_bias_bank(bk + q * BANK);
                __asm__ volatile("cvt.ub = acc(%0)\n" ::"r"(q == 3 ? last : keep) : "memory");
                __asm__ volatile("mxmem(%0, %1):cm = cvt\n" ::"r"(o + q * TILE), "r"(orng) : "memory");
            }
        }
    }
    __asm__ volatile("syncht\n" ::: "memory");
}

/* async epilogue: workers 1..nw-1 start now, the executor joins after its next HMX panel */
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);

int mbh_linear(const mbh_op *op, uint8_t *base, uint32_t *hard_out)
{
    const int M = op->M, K = op->K, N = op->N, kt = op->kt, nt = op->nt;     /* nt even (host pads) */
    const int Kp = kt * 32;
    const int osz = 2, asz = 2;
    if (!(op->flags & MBH_F_OUT16) || ((op->flags & MBH_F_ADD) && !(op->flags & MBH_F_ADD16)) || (nt & 1))
        return AEE_EBADPARM;
    const int bias = (op->flags & MBH_F_BIAS) != 0, add = (op->flags & MBH_F_ADD) != 0;
    const uint8_t *Ad = base + op->in0;
    const float *rsd = (const float *)(base + op->in1);
    const uint16_t *addd = add ? (const uint16_t *)(base + op->in2) : NULL;
    const uint8_t *Wd = base + op->w, *Bd = base + op->bank;
    const float *csd = (const float *)(base + op->cs);
    uint8_t *outp[3] = {base + op->out0, base + op->out1, base + op->out2};
    const int nsplit = op->nout;
    const int split0[3] = {0, op->n0, op->n0 + op->n1}, splitn[3] = {op->n0, op->n1, op->n2};

    /* ---- VTCM plan ---- */
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t wtile = (uint32_t)kt * WT8;
    const uint32_t wall = (uint32_t)nt * wtile;
    uint8_t *banks = V + off; off = al(off + (uint32_t)nt * 4 * BANK, 256);
    float *cs = (float *)(V + off); off = al(off + (uint32_t)nt * 32 * 8, 128);
    int pw, resident;
    uint8_t *Wb[2];
    if (wall <= (3u << 20)) {
        resident = 1;
        pw = nt;
        Wb[0] = Wb[1] = V + off;
        off = al(off + wall, 2048);
    } else {
        resident = 0;
        pw = (int)((1u << 20) / wtile);
        if (pw < 2) pw = 2;
        pw &= ~1;
        if (pw > nt) pw = nt;
        if ((uint32_t)pw * wtile * 2 > (5u << 20)) return AEE_ENOMEMORY;      /* K too large for a 2-tile panel */
        Wb[0] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
        Wb[1] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
    }
    const int pc = pw < PC_MAX ? pw : PC_MAX;
    /* per row of a block: raw + tiles + 2 x C planes + 2 x out staging + addend staging + row scale */
    /* per row of a block: tiles + 2 x C planes + 2 x out staging + addend staging + row scale; raw staging only for
     * the rows that exist (M = 1 layers with K = 32768) */
    const int qf = (op->flags & MBH_F_QFUSE) != 0, in16 = (op->flags & MBH_F_IN16) != 0;
    const int Kv = (K + 63) & ~63;
    const uint32_t rstr = qf ? al((uint32_t)Kv, 128) : (uint32_t)Kp;                 /* int8 staging row stride */
    const int i2c = qf && (op->flags & MBH_F_I2C);
    const uint32_t xstr = qf ? al((uint32_t)Kv * (in16 ? 2 : 4) + (i2c ? 128 : 0), 128) : 0;   /* float rows (fused quantize) */
    float *civ = NULL;
    float *cev = NULL;
    uint8_t *qvb = NULL;
    if (qf) {
        civ = (float *)(V + off); off = al(off + (uint32_t)Kv * 4 + 512, 128);
        cev = (float *)(V + off); off = al(off + (uint32_t)Kv * 4 + 512, 128);
        qvb = V + off; off = al(off + MBH_QV_BYTES * MBH_MAXW, 2048);
    }
    const uint32_t rowb = 1u * Kp + 2u * pc * 128 + 2u * pc * 32 * osz + (add ? (uint32_t)pc * 32 * asz : 0) + 4;
    const uint32_t avail = g_vtcm_size - off - 16384;
    const int Mp = (M + 63) & ~63;
    int MB = Mp > 8192 ? 8192 : Mp;
    if (i2c && MB > 4096) MB = 4096;
    while (MB >= 64 && (uint64_t)MB * rowb + (uint64_t)(MB < M ? MB : M) * (rstr + xstr) + 8 * 2048 + (i2c ? mbh_i2c_scratch(op, MB) : 0) > avail)
        MB -= 64;
    if (MB < 64) return AEE_ENOMEMORY;
    uint8_t *raw = V + off; off = al(off + (uint32_t)(MB < M ? MB : M) * rstr + 128, 2048);
    uint8_t *xst = NULL;
    if (qf) { xst = V + off; off = al(off + (uint32_t)(MB < M ? MB : M) * xstr + 128, 2048); }
    uint8_t *tiles = V + off; off = al(off + (uint32_t)MB * Kp, 2048);
    uint8_t *Cb[2];
    Cb[0] = V + off; off = al(off + (uint32_t)MB * pc * 128, 2048);
    Cb[1] = V + off; off = al(off + (uint32_t)MB * pc * 128, 2048);
    uint16_t *ob[2];
    ob[0] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pc * 32 * osz, 128);
    ob[1] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pc * 32 * osz, 128);
    uint16_t *ab = NULL;
    if (add) { ab = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pc * 32 * asz, 128); }
    float *rs = (float *)(V + off); off = al(off + (uint32_t)MB * 4, 128);
    uint8_t *i2cs = NULL;
    if (i2c) { off = al(off, 2048); i2cs = V + off; off += mbh_i2c_scratch(op, MB); }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;

    /* ---- constants ---- */
    if (qf) { memset(civ, 0, (size_t)Kv * 4 + 512); mbh_dma_wait(mbh_dma_1d(civ, base + op->in1, (uint32_t)K * 4)); mbh_ci_order(civ, cev, Kv, in16); }
    mbh_dma_1d(banks, Bd, (uint32_t)nt * 4 * BANK);
    int last = mbh_dma_1d(cs, csd, (uint32_t)nt * 32 * 8);
    const int npw = (nt + pw - 1) / pw;
    if (resident) last = mbh_dma_1d(Wb[0], Wd, wall);
    mbh_dma_wait(last);

    uint32_t hard = 0;
    g_lstat[7]++;
    int out_dma[2] = {-1, -1};
    const int nw = mbh_nworkers();
    epi_ctx ec[2];
    for (int rb = 0; rb < M; rb += MB) {
        const int rows = M - rb < MB ? M - rb : MB, nrt = (rows + 63) >> 6;
        /* A block + row scales */
        const float *rsb;
        if (qf) {                                /* fused quantize: float rows -> int8 staging + row scales (cached) */
            static float rsheap[8192];
            uint64_t tq = mbh_qt();
            if (i2c) {
                int e = mbh_i2c_rows(op, base, rb, rows, xst, xstr, i2cs, MB);
                if (e) return e;
            } else
                mbh_dma_wait(mbh_dma_2d(xst, Ad + (size_t)rb * K * (in16 ? 2 : 4), (uint32_t)K * (in16 ? 2 : 4), (uint32_t)rows, xstr,
                                        (uint32_t)K * (in16 ? 2 : 4)));
            g_lstat[11] += mbh_qt() - tq;
            const uint64_t tq2 = mbh_qt();
            mbh_quant_rows(xst, (int)xstr, civ, (int8_t *)raw, (int)rstr, rsheap, K, rows, in16, cev, qvb);
            g_lstat[10] += mbh_qt() - tq2;
            g_lstat[1] += mbh_qt() - tq;
            rsb = rsheap;
        } else {
            mbh_dma_2d(raw, Ad + (size_t)rb * K, (uint32_t)K, (uint32_t)rows, (uint32_t)Kp, (uint32_t)K);
            mbh_dma_drain();
            mbh_inval(rsd + rb, (uint32_t)rows * 4);      /* row scales read as scalars through the DSP cache (a scalar
                                                             VTCM load costs about 45 cycles, probe 12) */
            rsb = rsd + rb;
        }
        (void)rs;
        pack_ctx pk = {raw, tiles, Kp, kt, nrt * 16};
        pk.rstride = (int)rstr;
        atomic_store(&pk.next, 0);
        uint64_t tp = mbh_qt();
        mbh_parallel(pack_task, &pk, nw);
        g_lstat[2] += mbh_qt() - tp;
        /* weight panels */
        int wnext = -1;
        if (!resident) wnext = mbh_dma_1d(Wb[0], Wd, (uint32_t)(pw < nt ? pw : nt) * wtile);
        int pending = 0, pbuf = 0;               /* epilogue in flight on ec[pbuf] */
        int pcol[2] = {0, 0};                    /* first column tile of the panel in ec[] */
        int jc = 0;                              /* compute panel counter (C / staging buffer parity) */
        for (int p = 0; p < npw; p++) {
            const int ct0 = p * pw, pwn = nt - ct0 < pw ? nt - ct0 : pw;
            uint8_t *W = Wb[resident ? 0 : (p & 1)];
            if (!resident) {
                mbh_dma_wait(wnext);                 /* HMX finished panel p-1 (hmx_panel ends with syncht) */
                if (p + 1 < npw) {
                    const int n2 = nt - (p + 1) * pw < pw ? nt - (p + 1) * pw : pw;
                    wnext = mbh_dma_1d(Wb[(p + 1) & 1], Wd + (size_t)(p + 1) * pw * wtile, (uint32_t)n2 * wtile);
                }
            }
            for (int q = 0; q < pwn; q += pc, jc++) {
                const int ctile = ct0 + q, pcn = pwn - q < pc ? pwn - q : pc;    /* pcn even */
                const int b = jc & 1;
                /* C planes for this panel (the epilogue of the other buffer may still run on the workers) */
                uint64_t th = mbh_qt();
                hmx_panel(tiles, W + (size_t)q * wtile, banks + (size_t)ctile * 4 * BANK, Cb[b], nrt, pcn, kt);
                g_lstat[0] += mbh_qt() - th;
                if (pending) {
                    th = mbh_qt();
                    mbh_join(epi_task, &ec[pbuf]);
                    g_lstat[1] += mbh_qt() - th;
                    pending = 0;
                    hard += atomic_load(&ec[pbuf].hard);
                    /* stage out the finished panel */
                    epi_ctx *e = &ec[pbuf];
                    const int c0 = pcol[pbuf] * 32, cw = e->pc * 32;
                    for (int s = 0; s < nsplit; s++) {
                        const int lo = c0 > split0[s] ? c0 : split0[s];
                        const int hi = c0 + cw < split0[s] + splitn[s] ? c0 + cw : split0[s] + splitn[s];
                        if (hi <= lo) continue;
                        out_dma[pbuf] = mbh_dma_2d(outp[s] + ((size_t)rb * splitn[s] + (lo - split0[s])) * osz,
                                                   (uint8_t *)e->outs + (size_t)(lo - c0) * osz, (uint32_t)(hi - lo) * osz,
                                                   (uint32_t)e->rows, (uint32_t)splitn[s] * osz, (uint32_t)cw * osz);
                    }
                }
                /* epilogue of this panel */
                mbh_dma_wait(out_dma[b]);
                epi_ctx *e = &ec[b];
                e->C = Cb[b];
                e->outs = ob[b];
                e->adds = NULL;
                if (add) {
                    const int c0 = ctile * 32, cw = c0 + pcn * 32 <= N ? pcn * 32 : N - c0;
                    mbh_dma_wait(mbh_dma_2d(ab, (const uint8_t *)(addd + (size_t)rb * N + c0), (uint32_t)cw * asz, (uint32_t)rows,
                                            (uint32_t)pcn * 32 * asz, (uint32_t)N * asz));
                    e->adds = ab;
                }
                e->rs = rsb;
                e->ws = cs + ctile * 32;
                e->bs = cs + nt * 32 + ctile * 32;
                e->pc = pcn;
                e->nrt = nrt;
                e->rows = rows;
                e->bias = bias;
                e->add = add;
                atomic_store(&e->next, 0);
                atomic_store(&e->hard, 0);
                pcol[b] = ctile;
                if (add) {                       /* one addend staging buffer: finish this panel before the next */
                    mbh_parallel(epi_task, e, nw);
                    hard += atomic_load(&e->hard);
                    const int c0 = ctile * 32, cw = e->pc * 32;
                    for (int s = 0; s < nsplit; s++) {
                        const int lo = c0 > split0[s] ? c0 : split0[s];
                        const int hi = c0 + cw < split0[s] + splitn[s] ? c0 + cw : split0[s] + splitn[s];
                        if (hi <= lo) continue;
                        out_dma[b] = mbh_dma_2d(outp[s] + ((size_t)rb * splitn[s] + (lo - split0[s])) * osz,
                                                (uint8_t *)e->outs + (size_t)(lo - c0) * osz, (uint32_t)(hi - lo) * osz,
                                                (uint32_t)e->rows, (uint32_t)splitn[s] * osz, (uint32_t)cw * osz);
                    }
                } else {
                    mbh_launch(epi_task, e, nw);
                    pending = 1;
                    pbuf = b;
                }
            }
        }
        if (pending) {
            mbh_join(epi_task, &ec[pbuf]);
            pending = 0;
            hard += atomic_load(&ec[pbuf].hard);
            epi_ctx *e = &ec[pbuf];
            const int c0 = pcol[pbuf] * 32, cw = e->pc * 32;
            for (int s = 0; s < nsplit; s++) {
                const int lo = c0 > split0[s] ? c0 : split0[s];
                const int hi = c0 + cw < split0[s] + splitn[s] ? c0 + cw : split0[s] + splitn[s];
                if (hi <= lo) continue;
                out_dma[pbuf] = mbh_dma_2d(outp[s] + ((size_t)rb * splitn[s] + (lo - split0[s])) * osz,
                                           (uint8_t *)e->outs + (size_t)(lo - c0) * osz, (uint32_t)(hi - lo) * osz,
                                           (uint32_t)e->rows, (uint32_t)splitn[s] * osz, (uint32_t)cw * osz);
            }
        }
        const uint64_t td = mbh_qt();
        mbh_dma_drain();                         /* staging buffers and A are reused by the next block */
        g_lstat[12] += mbh_qt() - td;
        out_dma[0] = out_dma[1] = -1;
    }
    mbh_dma_drain();
    *hard_out = hard;
    return 0;
}
