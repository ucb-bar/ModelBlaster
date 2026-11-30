/* htp-qnn252-r4-clip: the hexp_neg lookup table (mbhtp_hexp.h) and probe 40 (exhaustive equality + timing). */
#include <stdlib.h>
#include <string.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"
#include "mbhtp_hexp.h"

static uint16_t g_hexp_tab[65536] __attribute__((aligned(128)));
static int g_hexp_built;
const uint16_t *mbh_hexp_table(void)
{
    if (!g_hexp_built) {
        uint16_t xb[64] __attribute__((aligned(128)));
        for (int i = 0; i < 1024; i++) {
            for (int j = 0; j < 64; j++) xb[j] = (uint16_t)(64 * i + j);
            vst(g_hexp_tab + 64 * i, hexp_neg(vld(xb)));
        }
        g_hexp_built = 1;
    }
    return g_hexp_tab;
}

/* probe 40. src int32: [0] mode, [1] vectors per thread, [2] input set (0: negatives in [-17, 0], 1: any 16 bits).
 * mode 0 (exhaustive, m >= 384 KB): dst = hexp_neg(i) | hexp_neg3(i) | hexp_neg2(i) (i = 0 .. 65535, bit patterns),
 *   st[1] hexp_neg3 mismatches vs hexp_neg, st[2] hexp_neg2 mismatches, st[3] DDR table vs a second hexp_neg evaluation,
 *   st[4] smallest positive bit pattern where hexp_neg2 differs, st[5] hexp_neg2 mismatches among sign-bit-set patterns,
 *   st[7] table gather (hexp_lut) mismatches.
 * mode 1 (timing, qtimer ticks): sm2-style loop (load, exp, store, fp32 sums, four chains): st[1] hexp_neg 1 thread,
 *   st[2] lut 1 thread, st[3] hexp_neg on the 3 workers (executor idle), st[4] lut on the 3 workers, st[5] hexp_neg2 1
 *   thread, st[7] hexp_neg2 on the 3 workers, st[6] table copy DDR -> VTCM (HVX, 1 thread). */
typedef struct { uint8_t *in, *out; const uint16_t *tab; int nv, lut, skip0; float sum[4]; } hx_ctx;
static void hx_unr(hx_ctx *c, int w)
{
    const uint8_t *in = c->in + (size_t)w * c->nv * 128;
    uint8_t *out = c->out + (size_t)w * c->nv * 128;
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0;
    switch (c->lut) {
    case 40:
    for (int p = 0; p + 4 <= c->nv; p += 4) {
        const uint8_t *a = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg(vld(a + 0)); const HVX_Vector e1 = hexp_neg(vld(a + 128)); const HVX_Vector e2 = hexp_neg(vld(a + 256)); const HVX_Vector e3 = hexp_neg(vld(a + 384));
        vst(o + 0, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
    }
    break;
    case 80:
    for (int p = 0; p + 8 <= c->nv; p += 8) {
        const uint8_t *a = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg(vld(a + 0)); const HVX_Vector e1 = hexp_neg(vld(a + 128)); const HVX_Vector e2 = hexp_neg(vld(a + 256)); const HVX_Vector e3 = hexp_neg(vld(a + 384)); const HVX_Vector e4 = hexp_neg(vld(a + 512)); const HVX_Vector e5 = hexp_neg(vld(a + 640)); const HVX_Vector e6 = hexp_neg(vld(a + 768)); const HVX_Vector e7 = hexp_neg(vld(a + 896));
        vst(o + 0, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3); vst(o + 512, e4); vst(o + 640, e5); vst(o + 768, e6); vst(o + 896, e7);
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e4), w1 = Q6_Wsf_vcvt_Vhf(e5), w2 = Q6_Wsf_vcvt_Vhf(e6), w3 = Q6_Wsf_vcvt_Vhf(e7);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
    }
    break;
    case 42:
    for (int p = 0; p + 4 <= c->nv; p += 4) {
        const uint8_t *a = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg2(vld(a + 0)); const HVX_Vector e1 = hexp_neg2(vld(a + 128)); const HVX_Vector e2 = hexp_neg2(vld(a + 256)); const HVX_Vector e3 = hexp_neg2(vld(a + 384));
        vst(o + 0, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
    }
    break;
    case 82:
    for (int p = 0; p + 8 <= c->nv; p += 8) {
        const uint8_t *a = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg2(vld(a + 0)); const HVX_Vector e1 = hexp_neg2(vld(a + 128)); const HVX_Vector e2 = hexp_neg2(vld(a + 256)); const HVX_Vector e3 = hexp_neg2(vld(a + 384)); const HVX_Vector e4 = hexp_neg2(vld(a + 512)); const HVX_Vector e5 = hexp_neg2(vld(a + 640)); const HVX_Vector e6 = hexp_neg2(vld(a + 768)); const HVX_Vector e7 = hexp_neg2(vld(a + 896));
        vst(o + 0, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3); vst(o + 512, e4); vst(o + 640, e5); vst(o + 768, e6); vst(o + 896, e7);
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
        { const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e4), w1 = Q6_Wsf_vcvt_Vhf(e5), w2 = Q6_Wsf_vcvt_Vhf(e6), w3 = Q6_Wsf_vcvt_Vhf(e7);
          s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2))); s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
          s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3))); s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3))); }
    }
    break;
    }
    HVX_Vector s = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3));
    float tmp[32] __attribute__((aligned(128)));
    vst(tmp, s);
    c->sum[w & 3] = tmp[0];
}
static void hx_task(void *vc, int w, int nw)
{
    (void)nw;
    hx_ctx *c = vc;
    if (c->skip0 && w == 0) return;
    const uint8_t *in = c->in + (size_t)w * c->nv * 128;
    uint8_t *out = c->out + (size_t)w * c->nv * 128;
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0;
    if (c->lut >= 10) { hx_unr(c, w); return; }
    for (int p = 0; p + 4 <= c->nv; p += 4) {
        const uint8_t *a = in + (size_t)p * 128;
        uint8_t *o = out + (size_t)p * 128;
        HVX_Vector e0, e1, e2, e3;
        if (c->lut == 2) {
            e0 = hexp_neg2(vld(a)); e1 = hexp_neg2(vld(a + 128)); e2 = hexp_neg2(vld(a + 256)); e3 = hexp_neg2(vld(a + 384));
            vst(o, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        } else if (c->lut) {
            e0 = hexp_lut(vld(a), c->tab, (HVX_Vector *)o);
            e1 = hexp_lut(vld(a + 128), c->tab, (HVX_Vector *)(o + 128));
            e2 = hexp_lut(vld(a + 256), c->tab, (HVX_Vector *)(o + 256));
            e3 = hexp_lut(vld(a + 384), c->tab, (HVX_Vector *)(o + 384));
        } else {
            e0 = hexp_neg(vld(a)); e1 = hexp_neg(vld(a + 128)); e2 = hexp_neg(vld(a + 256)); e3 = hexp_neg(vld(a + 384));
            vst(o, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        }
        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2)));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3)));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3)));
    }
    HVX_Vector s = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3));
    float tmp[32] __attribute__((aligned(128)));
    vst(tmp, s);
    c->sum[w & 3] = tmp[0];
}
static void tab_copy(uint16_t *dst, const uint16_t *src)
{
    for (int i = 0; i < 65536; i += 256) {
        const HVX_Vector a = vld(src + i), b = vld(src + i + 64), cc = vld(src + i + 128), d = vld(src + i + 192);
        vst(dst + i, a); vst(dst + i + 64, b); vst(dst + i + 128, cc); vst(dst + i + 192, d);
    }
}
/* mode 4: the sm2_one binary16 loop as it is (hexp_neg, vcvt sums) against the round-4 loop (hexp_neg3, hsum2 sums) on
 * nv vectors of the input set: st[1] / st[2] ticks, st[3] e mismatches (halfwords), st[4] sum mismatches (words) */
static void sm_ref(const uint8_t *in, uint8_t *out, int nv, HVX_Vector *S)
{
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0;
    for (int p = 0; p + 4 <= nv; p += 4) {
        const uint8_t *a0 = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg(vld(a0)), e1 = hexp_neg(vld(a0 + 128)), e2 = hexp_neg(vld(a0 + 256)), e3 = hexp_neg(vld(a0 + 384));
        vst(o, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(e0), w1 = Q6_Wsf_vcvt_Vhf(e1), w2 = Q6_Wsf_vcvt_Vhf(e2), w3 = Q6_Wsf_vcvt_Vhf(e3);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w2)));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w2)));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w1), Q6_V_lo_W(w3)));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w1), Q6_V_hi_W(w3)));
    }
    S[0] = s0; S[1] = s1; S[2] = s2; S[3] = s3;
}
static void sm_new(const uint8_t *in, uint8_t *out, int nv, HVX_Vector *S)
{
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0;
    for (int p = 0; p + 4 <= nv; p += 4) {
        const uint8_t *a0 = in + (size_t)p * 128; uint8_t *o = out + (size_t)p * 128;
        const HVX_Vector e0 = hexp_neg3(vld(a0)), e1 = hexp_neg3(vld(a0 + 128)), e2 = hexp_neg3(vld(a0 + 256)), e3 = hexp_neg3(vld(a0 + 384));
        vst(o, e0); vst(o + 128, e1); vst(o + 256, e2); vst(o + 384, e3);
        const HVX_VectorPair w02 = hsum2(e0, e2), w13 = hsum2(e1, e3);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_V_lo_W(w02));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_V_hi_W(w02));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_V_lo_W(w13));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_V_hi_W(w13));
    }
    S[0] = s0; S[1] = s1; S[2] = s2; S[3] = s3;
}
int mbh_hexp_probe(const uint8_t *src, int n, uint8_t *dst, int m, int64_t *stt, int ns)
{
    int32_t prm[3] = { 0, 4096, 0 };
    memcpy(prm, src, n < 12 ? (n > 0 ? n : 0) : 12);
    if (ns < 8) return AEE_EBADPARM;
    for (int i = 1; i < 8; i++) stt[i] = 0;
    uint8_t *V = g_vtcm;
    uint16_t *tab = (uint16_t *)V;                                    /* VTCM offset 0, 128 KB */
    const uint16_t *dt = mbh_hexp_table();
    uint64_t c0 = mbh_qt();
    tab_copy(tab, dt);
    stt[6] = (int64_t)(mbh_qt() - c0);
    if (prm[0] == 4) {
        const int nv = prm[1] & ~3;
        if (nv < 4 || (uint64_t)nv * 128 > (1u << 20)) return AEE_EBADPARM;
        uint8_t *in = V + (1u << 20), *o1 = V + (2u << 20), *o2 = V + (3u << 20);
        HVX_Vector *S = (HVX_Vector *)(V + (4u << 20));
        uint32_t r = 0x2468ace1u + (uint32_t)prm[2];
        uint16_t *x = (uint16_t *)in;
        for (int i = 0; i < nv * 64; i++) {             /* set 0: s - m in [-17, 0] uniform (+ a few at 0 and tiny);
                                                           set 1: any pattern with the sign bit set; set 2: [-2, 0.01] */
            r = r * 1664525u + 1013904223u;
            if (prm[2] == 1) x[i] = (uint16_t)((r >> 16) | 0x8000);
            else {
                float v = (prm[2] == 2 ? -2.01f : -17.0f) * (float)(r >> 8) * (1.0f / 16777216.0f);
                if (prm[2] == 2) v += 0.01f;
                __fp16 h = (__fp16)v;
                memcpy(&x[i], &h, 2);
            }
        }
        uint64_t a0 = mbh_qt();
        sm_ref(in, o1, nv, S);
        stt[1] = (int64_t)(mbh_qt() - a0);
        a0 = mbh_qt();
        sm_new(in, o2, nv, S + 4);
        stt[2] = (int64_t)(mbh_qt() - a0);
        int64_t me = 0, ms = 0;
        const uint16_t *e1 = (const uint16_t *)o1, *e2 = (const uint16_t *)o2;
        for (int i = 0; i < nv * 64; i++) me += e1[i] != e2[i];
        const uint32_t *w = (const uint32_t *)S;
        for (int i = 0; i < 128; i++) ms += w[i] != w[128 + i];
        stt[3] = me; stt[4] = ms;
        if (m >= 1024) memcpy(dst, S, 1024);
        return 0;
    }
    if (prm[0] == 5) {                  /* vmpyacc(acc, h, +-1) against vadd / vsub(acc, fp32(h)): nv vectors of 32 lanes x 2;
                                           st[1] add mismatches, st[2] sub mismatches, st[3] lanes, dst = first mismatch */
        const int nv = prm[1];
        uint32_t r = 0x9e3779b9u + (uint32_t)prm[2];
        int64_t ma = 0, ms = 0, first = -1;
        uint32_t *A = (uint32_t *)(V + (1u << 20)), *O = A + 64;
        uint16_t *H = (uint16_t *)(A + 32);
        const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00), mone = Q6_Vh_vsplat_R(0xBC00);
        for (int it = 0; it < nv; it++) {
            for (int i = 0; i < 32; i++) {               /* acc: random sign, exponent 2^-30 .. 2^10, mantissa; h: any finite */
                r = r * 1664525u + 1013904223u; const uint32_t e = 97 + (r >> 26) % 41;
                r = r * 1664525u + 1013904223u; A[i] = (r & 0x80000000u) | e << 23 | (r & 0x7fffffu);
            }
            for (int i = 0; i < 64; i++) {
                r = r * 1664525u + 1013904223u; uint16_t h = (uint16_t)(r >> 16);
                if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;                     /* no inf / NaN */
                if ((it & 3) == 1) h = (uint16_t)((h & 0x83ff) | (((A[i >> 1] >> 23) & 0xff) - 112 > 0 && ((A[i >> 1] >> 23) & 0xff) - 112 < 31 ?
                                     (((A[i >> 1] >> 23) & 0xff) - 112) << 10 : 0x3c00));   /* same binade as acc: cancellation */
                H[i] = h;
            }
            const HVX_Vector a = vld(A), hv = vld(H);
            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(hv);
            const HVX_VectorPair acc = Q6_W_vcombine_VV(a, a);
            const HVX_VectorPair m1 = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, hv, one), m2 = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, hv, mone);
            vst(O, Q6_Vsf_vadd_VsfVsf(a, Q6_V_lo_W(w))); vst(O + 32, Q6_Vsf_vadd_VsfVsf(a, Q6_V_hi_W(w)));
            vst(O + 64, Q6_V_lo_W(m1)); vst(O + 96, Q6_V_hi_W(m1));
            vst(O + 128, Q6_Vsf_vsub_VsfVsf(a, Q6_V_lo_W(w))); vst(O + 160, Q6_Vsf_vsub_VsfVsf(a, Q6_V_hi_W(w)));
            vst(O + 192, Q6_V_lo_W(m2)); vst(O + 224, Q6_V_hi_W(m2));
            for (int i = 0; i < 64; i++) {
                if (O[i] != O[64 + i]) { ma++; if (first < 0) { first = it * 64 + i; if (m >= 32) { uint32_t d[8] = { A[i & 31], H[2 * (i & 31) + (i >> 5)], O[i], O[64 + i], 0, 0, 0, 0 }; memcpy(dst, d, 32); } } }
                if (O[128 + i] != O[192 + i]) { ms++; if (first < 0) { first = it * 64 + i; if (m >= 32) { uint32_t d[8] = { A[i & 31], H[2 * (i & 31) + (i >> 5)], O[128 + i], O[192 + i], 1, 0, 0, 0 }; memcpy(dst, d, 32); } } }
            }
        }
        stt[1] = ma; stt[2] = ms; stt[3] = (int64_t)nv * 64; stt[4] = first;
        return 0;
    }
    if (prm[0] == 0) {
        if (m < 3 * 131072) return AEE_EBADPARM;
        uint16_t *xin = (uint16_t *)(V + (1u << 20)), *o1 = (uint16_t *)(V + (2u << 20)), *o2 = o1 + 65536;
        for (int i = 0; i < 65536; i++) xin[i] = (uint16_t)i;
        int64_t mm1 = 0, mm2 = 0, mm3 = 0;
        uint16_t *d0 = (uint16_t *)dst, *d1 = d0 + 65536, *d2 = d1 + 65536;
        for (int i = 0; i < 65536; i += 64) {
            const HVX_Vector x = vld(xin + i);
            vst(d0 + i, hexp_neg(x));
            vst(o2 + i, hexp_neg2(x));
            vst(o1 + i, hexp_neg3(x));
        }
        uint16_t *o3 = o2 + 65536;
        for (int i = 0; i < 65536; i += 64) hexp_lut(vld(xin + i), tab, (HVX_Vector *)(o3 + i));
        int64_t m4 = 0;
        for (int i = 0; i < 65536; i++) m4 += o3[i] != d0[i];
        stt[7] = m4;
        memcpy(d1, o1, 131072);
        memcpy(d2, o2, 131072);
        for (int i = 0; i < 65536; i++) { mm1 += d1[i] != d0[i]; mm2 += d2[i] != d0[i]; mm3 += dt[i] != d0[i]; }
        stt[1] = mm1; stt[2] = mm2; stt[3] = mm3;
        int lo = 0x7fff;                                             /* smallest positive bit pattern where hexp_neg2 differs */
        int64_t mneg = 0;
        for (int i = 0; i < 65536; i++) if (d2[i] != d0[i]) { if (i < 0x7c01 && i < lo) lo = i; if (i >= 0x8000) mneg++; }
        stt[4] = lo; stt[5] = mneg;
        return 0;
    }
    int nv = prm[1] & ~3;
    if (nv < 4 || (uint64_t)nv * 128 * 4 > (3u << 20)) return AEE_EBADPARM;
    static hx_ctx c;
    c.in = V + (1u << 20); c.out = V + (4u << 20); c.tab = tab; c.nv = nv;
    uint32_t r = 0x12345u;
    uint16_t *x = (uint16_t *)c.in;
    for (int i = 0; i < nv * 64 * 4; i++) {
        r = r * 1664525u + 1013904223u;
        if (prm[2] == 1) x[i] = (uint16_t)(r >> 16);
        else {                                            /* -17 .. 0 uniform in value, as binary16 bits */
            const float v = -17.0f * (float)(r >> 8) * (1.0f / 16777216.0f);
            __fp16 h = (__fp16)v;
            memcpy(&x[i], &h, 2);
        }
    }
    if (prm[0] == 2) {                                   /* st[1..6]: 1 thread, unroll 4 / 6 / 8 x (hexp_neg, hexp_neg2) */
        static const int ks[6] = { 40, 42, 80, 82, 2, 0 };
        c.skip0 = 0; c.nv = nv / 24 * 24;
        for (int k = 0; k < 6; k++) { c.lut = ks[k]; uint64_t a0 = mbh_qt(); hx_task(&c, 0, 1); stt[1 + k] = (int64_t)(mbh_qt() - a0); }
        stt[7] = c.nv;
        return 0;
    }
    for (int k = 0; k < 3; k++) {
        c.lut = k; c.skip0 = 0;
        uint64_t a0 = mbh_qt();
        hx_task(&c, 0, 1);
        if (k < 2) stt[1 + k] = (int64_t)(mbh_qt() - a0); else stt[5] = (int64_t)(mbh_qt() - a0);
        c.skip0 = 1;
        a0 = mbh_qt();
        mbh_parallel(hx_task, &c, mbh_nworkers());
        if (k < 2) stt[3 + k] = (int64_t)(mbh_qt() - a0); else stt[7] = (int64_t)(mbh_qt() - a0);
    }
    if (m >= 16) memcpy(dst, c.sum, 16);
    return 0;
}
