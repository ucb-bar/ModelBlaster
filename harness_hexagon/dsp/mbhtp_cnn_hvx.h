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

#endif
