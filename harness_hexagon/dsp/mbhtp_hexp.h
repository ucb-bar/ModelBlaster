/* htp-qnn252-r4-clip: the attention softmax's binary16 exp as a table lookup. The table holds hexp_neg (mbhtp_vmath.h,
 * the same arithmetic as mbhtp_attn.c's copy) evaluated by HVX at every one of the 65536 binary16 bit patterns, so a
 * lookup returns exactly what hexp_neg returns for any input (no domain assumption: positive inputs, -0 / +0,
 * subnormals, the clamp region, inf and NaN included). The lookup is one HVX gather of 64 halfwords from a 128 KB VTCM
 * region with word offsets (offset = 2 x bit pattern, widened by one vmpy). */
#ifndef MBHTP_HEXP_H
#define MBHTP_HEXP_H
#include "mbhtp_dsp.h"

#define MBH_HEXPT_BYTES (65536u * 2u)
/* the table in DDR (built by HVX on first use, executor thread; 128-byte aligned) */
const uint16_t *mbh_hexp_table(void);

/* e = hexp_neg(x) for the 64 binary16 lanes of x, written to dst (VTCM, 128-byte aligned) and returned.
 * tab = the table in VTCM (128 KB, must not cross a VTCM page). Vector word pair order: vmpy(uh, 2) widens as
 * {even lanes, odd lanes}, the order vgather(Vvv.w).h writes its halfwords in (verified exhaustively by probe 40). */
static inline HVX_Vector hexp_lut(HVX_Vector x, const uint16_t *tab, HVX_Vector *dst)
{
    const HVX_VectorPair off = Q6_Wuw_vmpy_VuhRuh(x, 0x00020002);
    Q6_vgather_ARMWw(dst, (uint32_t)(uintptr_t)tab, MBH_HEXPT_BYTES - 1, off);
    return *(volatile HVX_Vector *)dst;
}

/* hexp_neg with the 2^n scaling in 3 ops instead of 9 (18 HVX ops per 64 lanes instead of 24), bit-identical to hexp_neg
 * for every input x <= 1.0 (probe 40 checks all 65536 bit patterns; the softmax inputs are s - m <= ~ulp(m) / 2):
 *  - hexp_neg returns RN16(RN16(p s1) s2), s1 = 2^floor(n/2), s2 = 2^ceil(n/2), n = RN(y) in [-25, 0], p = 2^f in
 *    [0.70, 1.42]: p s1 >= 0.7 x 2^-13 is normal and exact, so the result is RN16(p 2^n) (one rounding).
 *  - here t = RN16(y + 1100) (ulp 1 on [1024, 2048), 1100 even like 1536: the same RN(y) with ties to even, the same
 *    f = y - (t - 1100)); t's bits are 0x6400 + 76 + n, so t << 10 = (n + 12) << 10 (mod 2^16; 76 = 12 + 64);
 *    q = bits(p) + (t << 10) = p 2^(n + 12) (exponent field 1 .. 27, normal, exact), and RN16(q 2^-12) = RN16(p 2^n). */
static inline HVX_Vector hexp_neg2(HVX_Vector x)
{
    x = Q6_Vhf_vmax_VhfVhf(x, Q6_Vh_vsplat_R(0xCC40));                                  /* -17 */
    const HVX_Vector y = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, Q6_Vh_vsplat_R(0x3DC5)),
                                            Q6_Vhf_vmpy_VhfVhf(x, Q6_Vh_vsplat_R(0x0D1E)));
    const HVX_Vector t = Q6_Vhf_vadd_VhfVhf(y, Q6_Vh_vsplat_R(0x644C));                  /* 1100 + RN(y) */
    const HVX_Vector f = Q6_Vhf_vsub_VhfVhf(y, Q6_Vhf_vsub_VhfVhf(t, Q6_Vh_vsplat_R(0x644C)));
    HVX_Vector p = Q6_Vh_vsplat_R(0x20ED);
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x2B1B));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x33B0));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x398C));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x3C00));
    const HVX_Vector q = Q6_Vh_vadd_VhVh(p, Q6_Vh_vasl_VhR(t, 10));                     /* p 2^(n + 12) */
    return Q6_Vhf_vmpy_VhfVhf(q, Q6_Vh_vsplat_R(0x0C00));                               /* x 2^-12, one rounding */
}

/* hexp_neg2 with the clamp as an unsigned halfword min (an integer op; equal to vmax(x, -17) on every bit pattern except
 * positive NaN) */
static inline HVX_Vector hexp_neg3(HVX_Vector x)
{
    x = Q6_Vuh_vmin_VuhVuh(x, Q6_Vh_vsplat_R(0xCC40));
    const HVX_Vector y = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, Q6_Vh_vsplat_R(0x3DC5)),
                                            Q6_Vhf_vmpy_VhfVhf(x, Q6_Vh_vsplat_R(0x0D1E)));
    const HVX_Vector t = Q6_Vhf_vadd_VhfVhf(y, Q6_Vh_vsplat_R(0x644C));
    const HVX_Vector f = Q6_Vhf_vsub_VhfVhf(y, Q6_Vhf_vsub_VhfVhf(t, Q6_Vh_vsplat_R(0x644C)));
    HVX_Vector p = Q6_Vh_vsplat_R(0x20ED);
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x2B1B));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x33B0));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x398C));
    p = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(p, f), Q6_Vh_vsplat_R(0x3C00));
    const HVX_Vector q = Q6_Vh_vadd_VhVh(p, Q6_Vh_vasl_VhR(t, 10));
    return Q6_Vhf_vmpy_VhfVhf(q, Q6_Vh_vsplat_R(0x0C00));
}
/* RN32(RN32(a + c) ...): the pair {lo, hi} of fp32(e0) + fp32(e2) as vcvt + vadd give it, in two ops: an exact widening
 * multiply by 1 and a widening multiply-accumulate (exact product, one rounding per add) */
static inline HVX_VectorPair hsum2(HVX_Vector e0, HVX_Vector e2)
{
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    return Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(e0, one), e2, one);
}
/* 32 x 32 transpose of 32-bit words: the five perfect-shuffle rounds of wt32_tiles (the same vshuff on the same operands),
 * evaluated in register blocks: rounds 1-2 close over the rows {i, i + 8, i + 16, i + 24} (8 groups of 4), rounds 3-5 over
 * the round-2 vectors {m + 4 j} (4 groups of 8); one VTCM round trip (tb, 32 vectors) instead of one per round.
 * Row p of the input at src + (p >> 4) * s1 + (p & 15) * s0; result vector p to dst + (p >> 4) * d1 + (p & 15) * d0. */
static inline void wt32_blk(const uint8_t *src, size_t s0, size_t s1, uint8_t *dst, size_t d0, size_t d1, HVX_Vector *tb)
{
    for (int i = 0; i < 8; i++) {
        const HVX_Vector x0 = *(const HVX_Vector *)(src + (size_t)i * s0), x1 = *(const HVX_Vector *)(src + (size_t)(i + 8) * s0),
                         x2 = *(const HVX_Vector *)(src + s1 + (size_t)i * s0), x3 = *(const HVX_Vector *)(src + s1 + (size_t)(i + 8) * s0);
        const HVX_VectorPair q1 = Q6_W_vshuff_VVR(x2, x0, -4); const HVX_Vector t0 = Q6_V_lo_W(q1), t1 = Q6_V_hi_W(q1);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(x3, x1, -4); const HVX_Vector t2 = Q6_V_lo_W(q2), t3 = Q6_V_hi_W(q2);
        const HVX_VectorPair q3 = Q6_W_vshuff_VVR(t2, t0, -4); const HVX_Vector t4 = Q6_V_lo_W(q3), t5 = Q6_V_hi_W(q3);
        const HVX_VectorPair q4 = Q6_W_vshuff_VVR(t3, t1, -4); const HVX_Vector t6 = Q6_V_lo_W(q4), t7 = Q6_V_hi_W(q4);
        tb[4 * i + 0] = t4; tb[4 * i + 1] = t5; tb[4 * i + 2] = t6; tb[4 * i + 3] = t7;
    }
    for (int m = 0; m < 4; m++) {
        const HVX_Vector x0 = tb[m + 0], x1 = tb[m + 4], x2 = tb[m + 8], x3 = tb[m + 12], x4 = tb[m + 16], x5 = tb[m + 20], x6 = tb[m + 24], x7 = tb[m + 28];
        const HVX_VectorPair q1 = Q6_W_vshuff_VVR(x4, x0, -4); const HVX_Vector t0 = Q6_V_lo_W(q1), t1 = Q6_V_hi_W(q1);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(x5, x1, -4); const HVX_Vector t2 = Q6_V_lo_W(q2), t3 = Q6_V_hi_W(q2);
        const HVX_VectorPair q3 = Q6_W_vshuff_VVR(x6, x2, -4); const HVX_Vector t4 = Q6_V_lo_W(q3), t5 = Q6_V_hi_W(q3);
        const HVX_VectorPair q4 = Q6_W_vshuff_VVR(x7, x3, -4); const HVX_Vector t6 = Q6_V_lo_W(q4), t7 = Q6_V_hi_W(q4);
        const HVX_VectorPair q5 = Q6_W_vshuff_VVR(t4, t0, -4); const HVX_Vector t8 = Q6_V_lo_W(q5), t9 = Q6_V_hi_W(q5);
        const HVX_VectorPair q6 = Q6_W_vshuff_VVR(t5, t1, -4); const HVX_Vector t10 = Q6_V_lo_W(q6), t11 = Q6_V_hi_W(q6);
        const HVX_VectorPair q7 = Q6_W_vshuff_VVR(t6, t2, -4); const HVX_Vector t12 = Q6_V_lo_W(q7), t13 = Q6_V_hi_W(q7);
        const HVX_VectorPair q8 = Q6_W_vshuff_VVR(t7, t3, -4); const HVX_Vector t14 = Q6_V_lo_W(q8), t15 = Q6_V_hi_W(q8);
        const HVX_VectorPair q9 = Q6_W_vshuff_VVR(t12, t8, -4); const HVX_Vector t16 = Q6_V_lo_W(q9), t17 = Q6_V_hi_W(q9);
        const HVX_VectorPair q10 = Q6_W_vshuff_VVR(t13, t9, -4); const HVX_Vector t18 = Q6_V_lo_W(q10), t19 = Q6_V_hi_W(q10);
        const HVX_VectorPair q11 = Q6_W_vshuff_VVR(t14, t10, -4); const HVX_Vector t20 = Q6_V_lo_W(q11), t21 = Q6_V_hi_W(q11);
        const HVX_VectorPair q12 = Q6_W_vshuff_VVR(t15, t11, -4); const HVX_Vector t22 = Q6_V_lo_W(q12), t23 = Q6_V_hi_W(q12);
        *(HVX_Vector *)(dst + (size_t)((8 * m + 0) >> 4) * d1 + ((8 * m + 0) & 15) * d0) = t16; *(HVX_Vector *)(dst + (size_t)((8 * m + 1) >> 4) * d1 + ((8 * m + 1) & 15) * d0) = t17; *(HVX_Vector *)(dst + (size_t)((8 * m + 2) >> 4) * d1 + ((8 * m + 2) & 15) * d0) = t18; *(HVX_Vector *)(dst + (size_t)((8 * m + 3) >> 4) * d1 + ((8 * m + 3) & 15) * d0) = t19; *(HVX_Vector *)(dst + (size_t)((8 * m + 4) >> 4) * d1 + ((8 * m + 4) & 15) * d0) = t20; *(HVX_Vector *)(dst + (size_t)((8 * m + 5) >> 4) * d1 + ((8 * m + 5) & 15) * d0) = t21; *(HVX_Vector *)(dst + (size_t)((8 * m + 6) >> 4) * d1 + ((8 * m + 6) & 15) * d0) = t22; *(HVX_Vector *)(dst + (size_t)((8 * m + 7) >> 4) * d1 + ((8 * m + 7) & 15) * d0) = t23;
    }
}
#endif
