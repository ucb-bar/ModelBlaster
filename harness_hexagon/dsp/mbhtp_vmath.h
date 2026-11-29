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
       EW_TANH, EW_CAST, EW_ADD_ALPHA, EW_SUB_ALPHA };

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
    }
    return a;
}
#endif
