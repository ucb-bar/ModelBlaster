/* HVX building blocks of the cnn kinds (dsp/mbhtp_cnn.c); header-only so cnn/hvx_test.c can check each one bit for
 * bit on hexagon-sim against a scalar reference (no HMX there). Byte lane semantics of every shuffle used here were
 * probed on hexagon-sim (v75). */
#ifndef MBHTP_CNN_HVX_H
#define MBHTP_CNN_HVX_H
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#define CV(p) (*(HVX_Vector *)(p))
#define CU(p) (*(HVX_UVector *)(p))

/* store the first n (1..128) bytes of v at any address p */
static inline __attribute__((always_inline)) void cnn_vstn(uint8_t *p, HVX_Vector v, int n)
{
    if (n >= 128) { CU(p) = v; return; }
    if (n <= 0) return;
    const uint32_t off = (uint32_t)(uintptr_t)p & 127u;
    uint8_t *b = (uint8_t *)((uintptr_t)p & ~(uintptr_t)127);
    HVX_Vector r = Q6_V_vlalign_VVR(v, v, off);              /* v[0] at byte off */
    const int e = (int)off + n;
    HVX_VectorPred lo = Q6_Q_vsetq_R(off);                    /* lanes < off */
    if (e <= 128) {
        HVX_VectorPred m = Q6_Q_and_QQn(Q6_Q_vsetq2_R(e), lo);  /* off <= lane < e */
        Q6_vmem_QRIV(m, b, r);
    } else {
        Q6_vmem_QRIV(Q6_Q_not_Q(lo), b, r);
        Q6_vmem_QRIV(Q6_Q_vsetq_R(e - 128), b + 128, r);
    }
}

/* store a full vector at any address as two masked aligned stores (no vmemu) */
static inline __attribute__((always_inline)) void cnn_vstn2(uint8_t *p, HVX_Vector v)
{
    const uint32_t off = (uint32_t)(uintptr_t)p & 127u;
    uint8_t *b = (uint8_t *)((uintptr_t)p & ~(uintptr_t)127);
    if (!off) { CV(b) = v; return; }
    HVX_Vector r = Q6_V_vlalign_VVR(v, v, off);
    HVX_VectorPred lo = Q6_Q_vsetq_R(off);
    Q6_vmem_QRIV(Q6_Q_not_Q(lo), b, r);
    Q6_vmem_QRIV(lo, b + 128, r);
}

/* copy n bytes (any alignment, n multiple of 1) VTCM -> VTCM with unaligned loads / stores; regions must not overlap */
static inline void cnn_copy(uint8_t *d, const uint8_t *s, int n)
{
    int i = 0;
    for (; i + 128 <= n; i += 128) CU(d + i) = CU(s + i);
    if (i < n) cnn_vstn(d + i, CU(s + i), n - i);
}

/* fill n bytes at p with a 128-byte pattern vector whose period is 32 bytes (pattern phase follows p - p0 multiple of 32) */
static inline void cnn_fill(uint8_t *p, HVX_Vector pat, int n)
{
    int i = 0;
    for (; i + 128 <= n; i += 128) CU(p + i) = pat;
    if (i < n) cnn_vstn(p + i, pat, n - i);
}

/* 4 x 32 byte rows (row-major [m][k]) -> HMX activation slice [k][m] (k * 4 + m) */
static inline __attribute__((always_inline)) HVX_Vector cnn_rows2act(HVX_Vector v)
{
    return Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(v));
}

/* paired variant (one byte shuffle per vector instead of two): two row-major vectors (rows 8p..8p+3, 8p+4..8p+7)
 * -> two activation-layout vectors whose tile rows are a permutation of the pixel rows inside each 8-row block (tile row
 * T = 4 R0 + 2 R2 + R1 of pixel row R); the HMX output rows come out in the same order and cnn_unperm8 restores them */
static inline __attribute__((always_inline)) void cnn_rows2act2(HVX_Vector a, HVX_Vector b, HVX_Vector *o0, HVX_Vector *o1)
{
    HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, -1);
    p = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -1);
    *o0 = Q6_V_lo_W(p); *o1 = Q6_V_hi_W(p);
}
static inline __attribute__((always_inline)) void cnn_unperm8(HVX_Vector a, HVX_Vector b, HVX_Vector *o0, HVX_Vector *o1)
{
    HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, -32);
    *o0 = Q6_V_lo_W(p); *o1 = Q6_V_hi_W(p);
}

/* 256-entry byte LUT (tables t0 = entries 0..127, t1 = 128..255 in the vlut32 segment layout of cnn_plan.lut_tables) */
static inline __attribute__((always_inline)) HVX_Vector cnn_lut(HVX_Vector x, HVX_Vector t0, HVX_Vector t1)
{
    HVX_Vector o = Q6_Vb_vlut32_VbVbI(x, t0, 0);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t0, 1);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t0, 2);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t0, 3);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t1, 4);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t1, 5);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t1, 6);
    o = Q6_Vb_vlut32or_VbVbVbI(o, x, t1, 7);
    return o;
}

/* add: out = clamp(((a Ma + b Mb + C) >> S1) sat16 >> S2, 0, 255) per byte lane; coef = MAe MAo MBe MBo (int16 x 64
 * each) | Cee Ceo Coe Coo (int32 x 32 each) laid out by cnn_plan.add_coef_vectors */
typedef struct { HVX_Vector mae, mao, mbe, mbo, cee, ceo, coe, coo; int s1, s2; } cnn_addc;
static inline __attribute__((always_inline)) HVX_Vector cnn_add(HVX_Vector a, HVX_Vector b, const cnn_addc *c)
{
    HVX_VectorPair A = Q6_Wuh_vzxt_Vub(a), B = Q6_Wuh_vzxt_Vub(b);   /* lo = even bytes, hi = odd bytes (uh) */
    HVX_VectorPair pe = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(A), c->mae);
    pe = Q6_Ww_vmpyacc_WwVhVh(pe, Q6_V_lo_W(B), c->mbe);
    HVX_VectorPair po = Q6_Ww_vmpy_VhVh(Q6_V_hi_W(A), c->mao);
    po = Q6_Ww_vmpyacc_WwVhVh(po, Q6_V_hi_W(B), c->mbo);
    HVX_Vector e0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pe), c->cee), e1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(pe), c->ceo);
    HVX_Vector o0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(po), c->coe), o1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(po), c->coo);
    HVX_Vector he = Q6_Vh_vasr_VwVwR_sat(e1, e0, c->s1);
    HVX_Vector ho = Q6_Vh_vasr_VwVwR_sat(o1, o0, c->s1);
    return Q6_Vub_vasr_VhVhR_sat(ho, he, c->s2);
}

/* 16-bit planes: (lo, hi) byte vectors of 4 px x 32 lanes <-> two uint16 vectors (px 0-1, px 2-3; halfword i = lane i % 32) */
static inline __attribute__((always_inline)) void cnn_join16(HVX_Vector lo, HVX_Vector hi, HVX_Vector *h0, HVX_Vector *h1)
{
    HVX_VectorPair p = Q6_W_vshuff_VVR(hi, lo, -1);
    *h0 = Q6_V_lo_W(p); *h1 = Q6_V_hi_W(p);
}
static inline __attribute__((always_inline)) void cnn_split16(HVX_Vector h0, HVX_Vector h1, HVX_Vector *lo, HVX_Vector *hi)
{
    HVX_VectorPair p = Q6_W_vdeal_VVR(h1, h0, -1);
    *lo = Q6_V_lo_W(p); *hi = Q6_V_hi_W(p);
}
/* 16-bit add: q = clamp((qa Ma + qb Mb + C) >> S, 0, 65535); ma / mb: uint16 coefficient per halfword lane (< 2^14),
 * ce / co: int32 C of the even / odd halfwords (vmpy even/odd split) */
typedef struct { HVX_Vector ma, mb, ce, co; int s; } cnn_add16c;
static inline __attribute__((always_inline)) HVX_Vector cnn_add16h(HVX_Vector a, HVX_Vector b, const cnn_add16c *c)
{
    HVX_VectorPair pa = Q6_Wuw_vmpy_VuhVuh(a, c->ma), pb = Q6_Wuw_vmpy_VuhVuh(b, c->mb);
    HVX_Vector e = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pa), Q6_V_lo_W(pb)), c->ce);
    HVX_Vector o = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(pa), Q6_V_hi_W(pb)), c->co);
    return Q6_Vuh_vasr_VwVwR_sat(o, e, c->s);
}

/* 32 byte streams x 128 pixels -> 32 vectors of [4 px][32 streams] (byte transpose, 5 rounds of byte shuffles):
 * in[k][p] -> out[p >> 2][(p & 3) * 32 + k]; x and t are 32-vector buffers (VTCM scratch on the DSP: arrays of this
 * size on the stack spill to DDR), the result is returned (x or t) */
static inline HVX_Vector *cnn_tr32x128p(HVX_Vector *x, HVX_Vector *t)
{
    HVX_Vector *a = x, *b = t;
    /* round r inserts stream bit (4 - r) at the bottom of the byte address and pops pixel bit (6 - r) */
    for (int r = 0; r < 5; r++) {
        const int h = 16 >> r;                 /* pair distance in the current vector numbering */
        for (int j = 0; j < 32; j++) {
            if (j & h) continue;
            HVX_VectorPair p = Q6_W_vshuff_VVR(a[j + h], a[j], -1);
            b[j] = Q6_V_lo_W(p);
            b[j + h] = Q6_V_hi_W(p);
        }
        HVX_Vector *tt = a; a = b; b = tt;
    }
    return a;
}
static inline void cnn_tr32x128(HVX_Vector *x, HVX_Vector *out)
{
    HVX_Vector t[32];
    HVX_Vector *a = cnn_tr32x128p(x, t);
    for (int j = 0; j < 32; j++) out[j] = a[j];
}

/* same transpose in two memory passes (rounds 1-2 on register groups {j, j+8, j+16, j+24}, rounds 3-5 on groups of 8
 * consecutive vectors); result in x, t is scratch */
static inline void cnn_tr32x128_2p(HVX_Vector *restrict x, HVX_Vector *restrict t)
{
    for (int j = 0; j < 8; j++) {
        HVX_Vector a = x[j], b = x[j + 8], c = x[j + 16], d = x[j + 24];
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(c, a, -1), p1 = Q6_W_vshuff_VVR(d, b, -1);
        HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -1);
        HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -1);
        t[j] = Q6_V_lo_W(q0); t[j + 8] = Q6_V_hi_W(q0); t[j + 16] = Q6_V_lo_W(q1); t[j + 24] = Q6_V_hi_W(q1);
    }
    for (int g = 0; g < 32; g += 8) {           /* named registers: the array form spills to the (DDR) stack */
        HVX_Vector v0 = t[g], v1 = t[g + 1], v2 = t[g + 2], v3 = t[g + 3], v4 = t[g + 4], v5 = t[g + 5], v6 = t[g + 6], v7 = t[g + 7];
#define CNN_SH1(a, b) do { HVX_VectorPair p_ = Q6_W_vshuff_VVR(b, a, -1); a = Q6_V_lo_W(p_); b = Q6_V_hi_W(p_); } while (0)
        CNN_SH1(v0, v4); CNN_SH1(v1, v5); CNN_SH1(v2, v6); CNN_SH1(v3, v7);
        CNN_SH1(v0, v2); CNN_SH1(v1, v3); CNN_SH1(v4, v6); CNN_SH1(v5, v7);
        CNN_SH1(v0, v1); CNN_SH1(v2, v3); CNN_SH1(v4, v5); CNN_SH1(v6, v7);
#undef CNN_SH1
        x[g] = v0; x[g + 1] = v1; x[g + 2] = v2; x[g + 3] = v3; x[g + 4] = v4; x[g + 5] = v5; x[g + 6] = v6; x[g + 7] = v7;
    }
}

/* 32 x 32 word transpose: in[px][w] (32 vectors of 32 words) -> out[w][px]; buffers as cnn_tr32x128p */
static inline HVX_Vector *cnn_tr32wp(HVX_Vector *x, HVX_Vector *t)
{
    HVX_Vector *a = x, *b = t;
    for (int r = 0; r < 5; r++) {
        const int h = 16 >> r;
        for (int j = 0; j < 32; j++) {
            if (j & h) continue;
            HVX_VectorPair p = Q6_W_vshuff_VVR(a[j + h], a[j], -4);
            b[j] = Q6_V_lo_W(p);
            b[j + h] = Q6_V_hi_W(p);
        }
        HVX_Vector *tt = a; a = b; b = tt;
    }
    return a;
}
static inline void cnn_tr32w(HVX_Vector *x, HVX_Vector *out)
{
    HVX_Vector t[32];
    HVX_Vector *a = cnn_tr32wp(x, t);
    for (int j = 0; j < 32; j++) out[j] = a[j];
}

/* 32 x 32 byte transpose in registers: v[j] = rows 4j..4j+3 x 32 lanes ([row][lane]) -> v[j] = lanes 4j..4j+3 x 32 rows
 * (byte (lane & 3) * 32 + row): three vdeal rounds (each pops lane bit 2 to the vector index and pushes a row bit to
 * the top of the byte address) + a two-step byte rotation */
static inline __attribute__((always_inline)) void cnn_tr32b(HVX_Vector *v)
{
    for (int h = 1; h <= 4; h <<= 1)
        for (int j = 0; j < 8; j++) {
            if (j & h) continue;
            HVX_VectorPair p = Q6_W_vdeal_VVR(v[j + h], v[j], -4);
            v[j] = Q6_V_lo_W(p);
            v[j + h] = Q6_V_hi_W(p);
        }
    for (int j = 0; j < 8; j++) v[j] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(v[j]));
}

/* cnn_tr32b on eight named registers (fully unrolled: the array form spills to the stack, which is DDR on the DSP;
 * hexagon-sim: 1088 -> 259 cycles per output unit) */
#define CNN_DL4(a, b) do { HVX_VectorPair p_ = Q6_W_vdeal_VVR(b, a, -4); a = Q6_V_lo_W(p_); b = Q6_V_hi_W(p_); } while (0)
#define CNN_DD(v) v = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(v))
#define CNN_TR32B_R(v0, v1, v2, v3, v4, v5, v6, v7) do { \
    CNN_DL4(v0, v1); CNN_DL4(v2, v3); CNN_DL4(v4, v5); CNN_DL4(v6, v7); \
    CNN_DL4(v0, v2); CNN_DL4(v1, v3); CNN_DL4(v4, v6); CNN_DL4(v5, v7); \
    CNN_DL4(v0, v4); CNN_DL4(v1, v5); CNN_DL4(v2, v6); CNN_DL4(v3, v7); \
    CNN_DD(v0); CNN_DD(v1); CNN_DD(v2); CNN_DD(v3); CNN_DD(v4); CNN_DD(v5); CNN_DD(v6); CNN_DD(v7); } while (0)

#endif
