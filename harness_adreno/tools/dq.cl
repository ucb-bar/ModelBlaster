// dq.cl: lins8 dequantisation variants for tools/dqtest.c
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef NOCONTRACT
#pragma OPENCL FP_CONTRACT OFF
#endif
float dq(int acc, float rs, float ws)                 /* = kernels.cl lins8 dq */
{
    float sh = rs * ws, sl = fma(rs, ws, -sh);
    int al = acc & 255, ahi = acc - al;
    if (acc == ahi || (acc < (1 << 24) && acc > -(1 << 24))) {
        float af = (float)acc;
        float p = af * sh, e = fma(af, sh, -p);
        return p + (e + af * sl);
    }
    float ah = (float)ahi, af2 = (float)al;
    float p = ah * sh, e = fma(ah, sh, -p);
    return p + ((e + af2 * sh) + ah * sl);
}
#define SIGN __global const int *acc, __global const float *rs, __global const float *ws, __global const float *bias, \
    __global float *yf, __global half *yh
__kernel void dq_cur(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]);
    v = v + bias[i];
    yf[i] = v; yh[i] = (half)v;
}
// the same with vstore_half_rte for the half output (explicit round-to-nearest-even)
__kernel void dq_rte(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]);
    v = v + bias[i];
    yf[i] = v; vstore_half_rte(v, i, yh);
}
// isolation: fma exactness (yf = fma(a, b, -fl(a*b)) for a = rs, b = ws), float(int), half conversion of an input
__kernel void dq_fma(SIGN)
{
    int i = get_global_id(0);
    float a = rs[i], b = ws[i] * 1e3f, p = a * b;
    yf[i] = fma(a, b, -p);
    yh[i] = (half)(bias[i] * 3.0f);
}
__kernel void dq_crte(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]) + bias[i];
    yf[i] = v; yh[i] = convert_half_rte(v);
}
__kernel void dq_cvt(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]) + bias[i];
    yf[i] = v; yh[i] = convert_half(v);
}
__kernel void dq_vs(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]) + bias[i];
    yf[i] = v; vstore_half(v, i, yh);
}
__kernel void dq_cvt8(SIGN)          /* vector conversion (what gemm8 / convh stores use): 8 lanes, lane 0 kept */
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]) + bias[i];
    half8 h = convert_half8((float8)(v));
    yf[i] = v; yh[i] = h.s0;
}
// exact float -> binary16 (RNE incl. subnormals): convert_half for |v| >= 2^-14, the subnormal mantissa by rint
half rnh(float v)
{
    float a = fabs(v);
    ushort hb = as_ushort(convert_half(v));
    ushort sb = (ushort)((as_uint(v) >> 16) & 0x8000u) | (ushort)rint(a * 16777216.0f);
    ushort r = a < 6.103515625e-05f ? sb : hb;
    return as_half(r);
}
__kernel void dq_fix(SIGN)
{
    int i = get_global_id(0);
    float v = dq(acc[i], rs[i], ws[i]) + bias[i];
    yf[i] = v; yh[i] = rnh(v);
}
