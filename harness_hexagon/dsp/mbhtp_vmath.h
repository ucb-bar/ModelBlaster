/* shared HVX helpers and fp32 vector math (bounded error, about 2 ulp) of the glue and fp16 HMX kinds */
#ifndef MBHTP_VMATH_H
#define MBHTP_VMATH_H
#include "mbhtp_dsp.h"

static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }
static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
static inline HVX_Vector fsplat(float f) { int32_t i; memcpy(&i, &f, 4); return Q6_V_vsplat_R(i); }

/* 64 elements (binary16 or fp32) <-> two sf vectors in element order */
static inline void ld64(const uint8_t *p, int h16, HVX_Vector *a, HVX_Vector *b)
{
    if (h16) {
        HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(vld(p));
        HVX_VectorPair o = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
        *a = Q6_V_lo_W(o);
        *b = Q6_V_hi_W(o);
    } else {
        *a = vld(p);
        *b = vld(p + 128);
    }
}
static inline void st64(uint8_t *p, int h16, HVX_Vector a, HVX_Vector b)
{
    if (h16) vst(p, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(a, b)));
    else { vst(p, a); vst(p + 128, b); }
}

/* ---- fp32 vector math (bounded error, about 2 ulp) ---- */
static inline HVX_Vector vrecip(HVX_Vector d)          /* 1/d, d normal */
{
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), d);
    const HVX_Vector two = fsplat(2.0f);
    for (int i = 0; i < 3; i++) r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    return r;
}
static inline HVX_Vector vexp(HVX_Vector x)            /* e^x, x clamped to [-87.3, 88.7] */
{
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, fsplat(-87.3f)), fsplat(88.7f));
    const HVX_Vector magic = fsplat(12582912.0f);       /* 1.5 * 2^23: RN to integer */
    HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, fsplat(1.44269504f)), magic);
    HVX_Vector n = Q6_Vw_vsub_VwVw(t, Q6_V_vsplat_R(0x4B400000));      /* integer n */
    HVX_Vector nf = Q6_Vsf_vsub_VsfVsf(t, magic);
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(0.693145752f)));
    r = Q6_Vsf_vsub_VsfVsf(r, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(1.42860677e-06f)));
    HVX_Vector p = fsplat(1.0f / 5040.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 720.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 120.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 24.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 6.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    /* scale by 2^n in two steps (n in [-126, 128]) */
    HVX_Vector n1 = Q6_Vw_vasr_VwR(n, 1), n2 = Q6_Vw_vsub_VwVw(n, n1);
    HVX_Vector s1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n1, Q6_V_vsplat_R(127)), 23);
    HVX_Vector s2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n2, Q6_V_vsplat_R(127)), 23);
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s1), s2);
}
static inline HVX_Vector vsigmoid(HVX_Vector x)
{
    /* clamp: vrecip's initial guess needs a normal, not huge divisor (sigmoid(-40) = 4e-18, sigmoid(40) = 1) */
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, fsplat(-40.0f)), fsplat(40.0f));
    return vrecip(Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), vexp(Q6_V_vxor_VV(x, Q6_V_vsplat_R(0x80000000)))));
}
static inline HVX_Vector vtanh(HVX_Vector x)           /* 1 - 2 / (e^2x + 1); odd-symmetric via |x| */
{
    const HVX_Vector sgn = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x80000000));
    const HVX_Vector ax = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff)), fsplat(10.0f));   /* tanh(10) = 1 in fp32 */
    HVX_Vector e = vexp(Q6_Vsf_vadd_VsfVsf(ax, ax));
    HVX_Vector t = Q6_Vsf_vsub_VsfVsf(fsplat(1.0f), Q6_Vsf_vmpy_VsfVsf(fsplat(2.0f), vrecip(Q6_Vsf_vadd_VsfVsf(e, fsplat(1.0f)))));
    /* small |x|: x - x^3/3 + 2x^5/15 (the formula above cancels) */
    HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(ax, ax);
    HVX_Vector ps = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, fsplat(2.0f / 15.0f)), fsplat(-1.0f / 3.0f));
    ps = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ps, x2), fsplat(1.0f));
    ps = Q6_Vsf_vmpy_VsfVsf(ps, ax);
    t = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(fsplat(0.02f), ax), ps, t);
    return Q6_V_vor_VV(t, sgn);
}
static inline HVX_Vector verf(HVX_Vector x)            /* Abramowitz-Stegun 7.1.26 refined: |err| < 1.5e-7 */
{
    const HVX_Vector sgn = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x80000000));
    const HVX_Vector ax = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff)), fsplat(10.0f));   /* erf(10) = 1 */
    HVX_Vector t = vrecip(Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), Q6_Vsf_vmpy_VsfVsf(fsplat(0.3275911f), ax)));
    HVX_Vector p = fsplat(1.061405429f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, t), fsplat(-1.453152027f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, t), fsplat(1.421413741f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, t), fsplat(-0.284496736f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, t), fsplat(0.254829592f));
    p = Q6_Vsf_vmpy_VsfVsf(p, t);
    HVX_Vector e = vexp(Q6_V_vxor_VV(Q6_Vsf_vmpy_VsfVsf(ax, ax), Q6_V_vsplat_R(0x80000000)));
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(fsplat(1.0f), Q6_Vsf_vmpy_VsfVsf(p, e));
    /* small |x|: 2/sqrt(pi) (x - x^3/3 + x^5/10) */
    HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(ax, ax);
    HVX_Vector ps = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, fsplat(0.1f)), fsplat(-1.0f / 3.0f));
    ps = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ps, x2), fsplat(1.0f));
    ps = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ps, ax), fsplat(1.12837917f));
    r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(fsplat(0.01f), ax), ps, r);
    return Q6_V_vor_VV(r, sgn);
}

enum { EW_ADD = 0, EW_SUB, EW_MUL, EW_MAX, EW_MIN, EW_MULS, EW_RELU, EW_SIGMOID, EW_GELU, EW_GELU_TANH, EW_SILU, EW_SILU_MUL,
       EW_TANH, EW_CAST, EW_ADD_ALPHA, EW_SUB_ALPHA, EW_SOFTPLUS,
       EW_ELU, EW_RELU6, EW_SIN, EW_RSQRT };                              /* vq-ports: elu (alpha = c), x > 0 ? x : alpha (e^x - 1); relu6 */
/* softplus = max(x, 0) + log1p(e^-|x|) (= x for x > 20 as in the reference); log1p(u) = 2 atanh(u / (2 + u)) */
static inline HVX_Vector vsoftplus(HVX_Vector x)
{
    const HVX_Vector ax = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    const HVX_Vector u = vexp(Q6_V_vxor_VV(ax, Q6_V_vsplat_R(0x80000000)));
    const HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(u, vrecip(Q6_Vsf_vadd_VsfVsf(fsplat(2.0f), u)));
    const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(s, s);
    HVX_Vector p = fsplat(1.0f / 11.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), fsplat(1.0f / 9.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), fsplat(1.0f / 7.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), fsplat(1.0f / 5.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), fsplat(1.0f / 3.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), fsplat(1.0f));
    const HVX_Vector l = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(2.0f), s), p);
    const HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, Q6_V_vzero()), x, Q6_V_vzero());
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, fsplat(20.0f)), x, Q6_Vsf_vadd_VsfVsf(r, l));
}

/* vq-lang-gd: sin(x): k = round(x / 2 pi) (magic-number rounding, |x| < 2^21), r = x - 2 pi k (two-constant
 * Cody-Waite), folded into [-pi/2, pi/2], odd Taylor polynomial to x^9 (|err| < 4e-6) */
static inline HVX_Vector vsin(HVX_Vector x)
{
    const HVX_Vector magic = fsplat(12582912.0f);
    const HVX_Vector k = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, fsplat(0.15915494309189535f)), magic), magic);
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(k, fsplat(6.28125f)));
    r = Q6_Vsf_vsub_VsfVsf(r, Q6_Vsf_vmpy_VsfVsf(k, fsplat(0.0019353071795864769f)));
    const HVX_Vector hp = fsplat(1.5707963267948966f), pi = fsplat(3.141592653589793f);
    r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(r, hp), Q6_Vsf_vsub_VsfVsf(pi, r), r);
    r = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), hp), r), Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), pi), r), r);
    const HVX_Vector r2 = Q6_Vsf_vmpy_VsfVsf(r, r);
    HVX_Vector p = fsplat(2.7557319e-6f);
    p = Q6_Vsf_vadd_VsfVsf(fsplat(-1.9841270e-4f), Q6_Vsf_vmpy_VsfVsf(r2, p));
    p = Q6_Vsf_vadd_VsfVsf(fsplat(8.3333333e-3f), Q6_Vsf_vmpy_VsfVsf(r2, p));
    p = Q6_Vsf_vadd_VsfVsf(fsplat(-0.16666667f), Q6_Vsf_vmpy_VsfVsf(r2, p));
    p = Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), Q6_Vsf_vmpy_VsfVsf(r2, p));
    return Q6_Vsf_vmpy_VsfVsf(r, p);
}

static inline HVX_Vector ew(int opc, HVX_Vector a, HVX_Vector b, HVX_Vector c)
{
    switch (opc) {
    case EW_ADD: return Q6_Vsf_vadd_VsfVsf(a, b);
    case EW_SUB: return Q6_Vsf_vsub_VsfVsf(a, b);
    case EW_MUL: return Q6_Vsf_vmpy_VsfVsf(a, b);
    case EW_MAX: return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, b), a, b);           /* a > b ? a : b */
    case EW_MIN: return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(b, a), a, b);           /* a < b ? a : b */
    case EW_MULS: return Q6_Vsf_vmpy_VsfVsf(a, c);
    case EW_RELU: return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, Q6_V_vzero()), a, Q6_V_vzero());
    case EW_SIGMOID: return vsigmoid(a);
    case EW_GELU: return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(0.5f), a),
                                            Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), verf(Q6_Vsf_vmpy_VsfVsf(a, fsplat(0.70710678118654752f)))));
    case EW_GELU_TANH: {
        HVX_Vector u = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(0.044715f), a), a), a);
        u = Q6_Vsf_vmpy_VsfVsf(fsplat(0.79788456080286536f), Q6_Vsf_vadd_VsfVsf(a, u));
        return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(0.5f), a), Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), vtanh(u)));
    }
    case EW_SILU: return Q6_Vsf_vmpy_VsfVsf(a, vsigmoid(a));
    case EW_SILU_MUL: return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a, vsigmoid(a)), b);
    case EW_TANH: return vtanh(a);
    case EW_CAST: return a;
    case EW_ADD_ALPHA: return Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(c, b));
    case EW_SUB_ALPHA: return Q6_Vsf_vsub_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(c, b));
    case EW_SOFTPLUS: return vsoftplus(a);
    case EW_RELU6: return Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(a, Q6_V_vzero()), fsplat(6.0f));
    case EW_SIN: return vsin(a);
    case EW_RSQRT: {                                  /* vq-lang-gd: 1/sqrt(a), a > 0 normal: bit-trick seed, 3 Newton steps */
        HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f3759df), Q6_Vw_vasr_VwR(a, 1));
        const HVX_Vector h = Q6_Vsf_vmpy_VsfVsf(a, fsplat(0.5f)), t15 = fsplat(1.5f);
        for (int i = 0; i < 3; i++) y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(t15, Q6_Vsf_vmpy_VsfVsf(h, Q6_Vsf_vmpy_VsfVsf(y, y))));
        return y;
    }
    case EW_ELU: return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, Q6_V_vzero()), a,
                                      Q6_Vsf_vmpy_VsfVsf(c, Q6_Vsf_vsub_VsfVsf(vexp(Q6_Vsf_vmin_VsfVsf(a, Q6_V_vzero())), fsplat(1.0f))));
    }
    return a;
}
/* fast variants for the opt-in fp16 HMX kinds (outputs rounded to binary16): e^x with one-step range reduction and a
 * degree-5 Taylor polynomial (relative error < 3e-6, x clamped to [-87.3, 88.7]); 1/d with two Newton steps (< 1.5e-5) */
static inline HVX_Vector vexp_fast(HVX_Vector x)
{
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, fsplat(-87.3f)), fsplat(88.7f));
    const HVX_Vector magic = fsplat(12582912.0f);
    const HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, fsplat(1.44269504f)), magic);
    const HVX_Vector nf = Q6_Vsf_vsub_VsfVsf(t, magic);
    const HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(nf, fsplat(0.693147181f)));
    HVX_Vector p = fsplat(1.0f / 120.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 24.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f / 6.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), fsplat(1.0f));
    /* t's bit pattern is 0x4B400000 + n: 2^n = (bits + 127 - 0x4B400000) << 23, n in [-126, 128) */
    const HVX_Vector s = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(t, Q6_V_vsplat_R(127 - 0x4B400000)), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, s);
}
static inline HVX_Vector vrecip2(HVX_Vector d)
{
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), d);
    const HVX_Vector two = fsplat(2.0f);
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    return r;
}
static inline HVX_Vector vsigmoid_fast(HVX_Vector x)
{
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, fsplat(-40.0f)), fsplat(40.0f));
    return vrecip2(Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), vexp_fast(Q6_V_vxor_VV(x, Q6_V_vsplat_R(0x80000000)))));
}
/* binary16 (IEEE hf, 64 lanes, 1 cycle per vmpy / vadd: probe 18) math for the fp16 HMX variant's softmax and fused
 * epilogues; errors of a few binary16 ulps (the outputs are binary16) */
#define HS(b) Q6_Vh_vsplat_R(b)
static inline HVX_Vector hmul(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vmpy_VhfVhf(a, b); }
static inline HVX_Vector hadd(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vadd_VhfVhf(a, b); }
static inline HVX_Vector hsub(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_vsub_VhfVhf(a, b); }
/* e^x for x <= ~0.2 (clamped at -17: e^-17 = 4e-8), subnormal results rounded through two binary16 scalings */
static inline HVX_Vector hexp_neg(HVX_Vector x)
{
    x = Q6_Vhf_vmax_VhfVhf(x, HS(0xCC40));                                  /* -17 */
    const HVX_Vector y = hadd(hmul(x, HS(0x3DC5)), hmul(x, HS(0x0D1E)));      /* x log2(e), split constant */
    const HVX_Vector t = hadd(y, HS(0x6600));                                /* 1536 + RN(y) */
    const HVX_Vector f = hsub(y, hsub(t, HS(0x6600)));                       /* y - n, in [-0.5, 0.5] */
    HVX_Vector p = HS(0x20ED);                                               /* 2^f, degree 4 */
    p = hadd(hmul(p, f), HS(0x2B1B));
    p = hadd(hmul(p, f), HS(0x33B0));
    p = hadd(hmul(p, f), HS(0x398C));
    p = hadd(hmul(p, f), HS(0x3C00));
    const HVX_Vector n = Q6_Vh_vsub_VhVh(t, HS(0x6600));                     /* n in [-25, 0] */
    const HVX_Vector n1 = Q6_Vh_vasr_VhR(n, 1), n2 = Q6_Vh_vsub_VhVh(n, n1);
    const HVX_Vector s1 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n1, HS(15)), 10), s2 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n2, HS(15)), 10);
    return hmul(hmul(p, s1), s2);
}
/* 1/d for d in [1, 2.5]: linear guess (error < 9 %), three Newton steps */
static inline HVX_Vector hrecip_12(HVX_Vector d)
{
    HVX_Vector r = hadd(HS(0x3D55), hmul(d, HS(0xB666)));                   /* 4/3 - 0.4 d */
    for (int i = 0; i < 3; i++) r = hmul(r, hsub(HS(0x4000), hmul(d, r)));
    return r;
}
/* sigmoid(z) = 1 / (1 + u) (z >= 0) or u / (1 + u) (z < 0), u = e^-|z| (no cancellation) */
static inline HVX_Vector hsigmoid(HVX_Vector z)
{
    const HVX_Vector az = Q6_V_vand_VV(z, HS(0x7fff));
    const HVX_Vector u = hexp_neg(Q6_V_vxor_VV(az, HS(0x8000)));
    const HVX_Vector s = hrecip_12(hadd(HS(0x3C00), u));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(Q6_V_vzero(), z), hmul(u, s), s);
}
/* gelu(x) = 0.5 x (1 + erf(x / sqrt 2)); 1 + erf(z) = erfc(-z): A-S 7.1.26 erfc(|z|) = poly(t) e^{-z^2}, t = 1/(1 + p|z|) */
static inline HVX_Vector hgelu(HVX_Vector x)
{
    const HVX_Vector z = hmul(x, HS(0x39A8));
    const HVX_Vector az = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(z, HS(0x7fff)), HS(0x4480));     /* |z| <= 4.5 */
    const HVX_Vector t = hrecip_12(hadd(HS(0x3C00), hmul(az, HS(0x353E))));                 /* d in [1, 2.48] */
    HVX_Vector p = HS(0x3C3F);
    p = hadd(hmul(p, t), HS(0xBDD0));
    p = hadd(hmul(p, t), HS(0x3DB0));
    p = hadd(hmul(p, t), HS(0xB48D));
    p = hadd(hmul(p, t), HS(0x3414));
    p = hmul(p, t);
    const HVX_Vector c = hmul(p, hexp_neg(Q6_V_vxor_VV(hmul(az, az), HS(0x8000))));         /* erfc(|z|) */
    const HVX_Vector one_p_erf = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(Q6_V_vzero(), z), c, hsub(HS(0x4000), c));
    return hmul(hmul(x, HS(0x3800)), one_p_erf);
}
#endif
