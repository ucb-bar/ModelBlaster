//@@ common
// aocl kernels. Each section (a line "//@@" + name) is one program, built with this common prelude and per-op defines:
// T0..T3 = element types of inputs 0..3, U0..U2 = of outputs 0..2 (half / float / char / int), WT / BT = weight /
// bias element types, OPC = opcode, LWS = work-group size of row kernels. Numerics: fp16 storage, fp32 math, one
// round-to-nearest-even per stored binary16 value (ModelBlaster's _f16 contract, = harness_k3ir kern_ref.c).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define V4(T) CAT(T, 4)
#define V8(T) CAT(T, 8)
#define CVT4(T) CAT(convert_, V4(T))
#define CVT8(T) CAT(convert_, V8(T))
#ifndef T0
#define T0 half
#endif
#ifndef T1
#define T1 half
#endif
#ifndef T2
#define T2 half
#endif
#ifndef T3
#define T3 half
#endif
#ifndef U0
#define U0 half
#endif
#ifndef U1
#define U1 half
#endif
#ifndef U2
#define U2 half
#endif
#ifndef WT
#define WT half
#endif
#ifndef BT
#define BT float
#endif
#ifndef LWS
#define LWS 128
#endif
#define LDF(p, i) ((float)((p)[i]))

float wg_sum(float v, __local float *s)
{
    int l = get_local_id(0);
    s[l] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = LWS / 2; o > 0; o >>= 1) {
        if (l < o) s[l] += s[l + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = s[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}
float wg_max(float v, __local float *s)
{
    int l = get_local_id(0);
    s[l] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = LWS / 2; o > 0; o >>= 1) {
        if (l < o) s[l] = fmax(s[l], s[l + o]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = s[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

//@@ convh
// conv2d as an implicit GEMM over an NHWC copy of the input (IC % 8 == 0): weights in the gemm8 image layout, texel
// (oc/8, k) with k = (kh * KW + kw) * IC + ic. One work-item = 4 consecutive output pixels (flattened oh * OW + ow)
// x 8 output channels; per tap, 8 input channels per load (vload8 of the pixel's channel vector). Output NCHW.
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
#ifndef RELU
#define RELU 0
#endif
#ifdef NXW
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx + ((y) >> 14) * NXW, (y) & 16383))))
#else
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx, (y)))))
#endif
#define MKS(q) f = RB8(kb + q); c0 = mad((float8)(x0.s##q), f, c0); c1 = mad((float8)(x1.s##q), f, c1); \
    c2 = mad((float8)(x2.s##q), f, c2); c3 = mad((float8)(x3.s##q), f, c3);
__kernel void nchw2nhwc(__global const T0 *x, __global half *y, int C, int H, int W, int PH, int PW, int Cp)
{
    /* NCHW -> zero-bordered NHWC [H + 2 PH][W + 2 PW][C] (the border is zeroed once at allocation); 8 channels per
     * work-item, C % 8 == 0 */
    int p = (int)get_global_id(0), c = (int)get_global_id(1) * 8, HW = H * W;
    if (p >= HW || c >= Cp) return;
    int h = p / W, w = p - h * W;
    __global const T0 *xp = x + (long)c * HW + p;
    half8 v;
    if (c + 8 <= C)
        v = (half8)((half)xp[0], (half)xp[HW], (half)xp[2 * HW], (half)xp[3 * HW], (half)xp[4 * HW], (half)xp[5 * HW],
                    (half)xp[6 * HW], (half)xp[7 * HW]);
    else {
        half t[8];
        for (int j = 0; j < 8; j++) t[j] = c + j < C ? (half)xp[j * HW] : (half)0;
        v = vload8(0, t);
    }
    vstore8(v, 0, y + ((long)(h + PH) * (W + 2 * PW) + w + PW) * Cp + c);
}
__kernel void convh(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                    int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
#define BASE(i) int base##i; { int p = min(p0 + i, P - 1), oh = p / OW, ow = p - oh * OW; base##i = (oh * SH * IWp + ow * SW) * IC; }
    BASE(0) BASE(1) BASE(2) BASE(3)                           /* padded coordinates: no bounds checks */
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    for (int kh = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++) {
            int to = (kh * DH * IWp + kw * DW) * IC;
            __global const half *xp0 = x + base0 + to, *xp1 = x + base1 + to, *xp2 = x + base2 + to, *xp3 = x + base3 + to;
            int kt = (kh * KW + kw) * IC;
            for (int ic = 0; ic < IC; ic += 8) {
                float8 x0 = convert_float8(vload8(0, xp0 + ic)), x1 = convert_float8(vload8(0, xp1 + ic));
                float8 x2 = convert_float8(vload8(0, xp2 + ic)), x3 = convert_float8(vload8(0, xp3 + ic));
                int kb = kt + ic;
                MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
            }
        }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
#define OCJ(j) if (n0 + j < OC) { __global U0 *yo = y + (long)(n0 + j) * P + p0; \
        float4 ov = (float4)(c0.s##j, c1.s##j, c2.s##j, c3.s##j); \
        if (p0 + 4 <= P) vstore4(CVT4(U0)(ov), 0, yo); \
        else { yo[0] = (U0)ov.s0; if (p0 + 1 < P) yo[1] = (U0)ov.s1; if (p0 + 2 < P) yo[2] = (U0)ov.s2; } }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}

// convh2: convh with one flat k loop (k = tap * IC + ic) and 32-bit element offsets: the tap advances by counters, the
// four pixel rows are int offsets into x (no per-tap 64-bit pointers). Same arithmetic and output layout as convh.
__kernel void convh2(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0) BASE(1) BASE(2) BASE(3)
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int KT = KH * KW * IC, rowstep = DH * IWp * IC - KW * DW * IC;
    int to = 0, kwc = 0, icc = 0;
    for (int kb = 0; kb < KT; kb += 8) {
        int o = to + icc;
        float8 x0 = convert_float8(vload8(0, x + base0 + o)), x1 = convert_float8(vload8(0, x + base1 + o));
        float8 x2 = convert_float8(vload8(0, x + base2 + o)), x3 = convert_float8(vload8(0, x + base3 + o));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
        icc += 8;
        if (icc == IC) { icc = 0; to += DW * IC; if (++kwc == KW) { kwc = 0; to += rowstep; } }
    }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}

// convh3: convh2 with the four pixel-row pointers formed once (x + base_i) and the output written like gemm8's rows
// (pixel-major [P][OCp] scratch, vstore8) - isolates the NCHW epilogue (OUTNHWC 1) and the address form.
#ifndef OUTNHWC
#define OUTNHWC 0
#endif
__kernel __attribute__((reqd_work_group_size(8, 16, 1)))
void convh3(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0) BASE(1) BASE(2) BASE(3)
    __global const half *q0 = x + base0, *q1 = x + base1, *q2 = x + base2, *q3 = x + base3;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int KT = KH * KW * IC, rowstep = DH * IWp * IC - KW * DW * IC;
    int to = 0, kwc = 0, icc = 0;
    for (int kb = 0; kb < KT; kb += 8) {
        int o = to + icc;
        float8 x0 = convert_float8(vload8(0, q0 + o)), x1 = convert_float8(vload8(0, q1 + o));
        float8 x2 = convert_float8(vload8(0, q2 + o)), x3 = convert_float8(vload8(0, q3 + o));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
        icc += 8;
        if (icc == IC) { icc = 0; to += DW * IC; if (++kwc == KW) { kwc = 0; to += rowstep; } }
    }
    float8 bv = vload8(0, bias + n0);
#if OUTNHWC
    int OCp = (OC + 7) & ~7;
    vstore8(convert_half8(c0 + bv), 0, y + (long)p0 * OCp + n0);
    if (p0 + 1 < P) vstore8(convert_half8(c1 + bv), 0, y + (long)(p0 + 1) * OCp + n0);
    if (p0 + 2 < P) vstore8(convert_half8(c2 + bv), 0, y + (long)(p0 + 2) * OCp + n0);
    if (p0 + 3 < P) vstore8(convert_half8(c3 + bv), 0, y + (long)(p0 + 3) * OCp + n0);
#else
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
#endif
}

// convh4: pointer-increment form (the four row pointers advance by 8 per step, plus a row / tap jump), plus the
// gemm8 loop shape (k counter compared against KT) - the gemm8 address form applied to the conv
__kernel void convh4(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0) BASE(1) BASE(2) BASE(3)
    __global const half *q0 = x + base0, *q1 = x + base1, *q2 = x + base2, *q3 = x + base3;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int KT = KH * KW * IC, tapjump = DW * IC - IC, rowjump = DH * IWp * IC - KW * DW * IC;
    int kb = 0;
    for (int kh = 0; kh < KH; kh++) {
        for (int kw = 0; kw < KW; kw++) {
            for (int ic = 0; ic < IC; ic += 8, kb += 8) {
                float8 x0 = convert_float8(vload8(0, q0)), x1 = convert_float8(vload8(0, q1));
                float8 x2 = convert_float8(vload8(0, q2)), x3 = convert_float8(vload8(0, q3));
                MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
                q0 += 8; q1 += 8; q2 += 8; q3 += 8;
            }
            q0 += tapjump; q1 += tapjump; q2 += tapjump; q3 += tapjump;
        }
        q0 += rowjump; q1 += rowjump; q2 += rowjump; q3 += rowjump;
    }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}
// convg: gemm8's own body for a 1x1 stride-1 conv without padding (A = x as [P][IC], lda = IC), NCHW output
__kernel void convg(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, M = P, K = IC, lda = IC;
    if (n0 >= OC || p0 >= P) return;
    int m0 = p0;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    __global const half *a0 = x + (long)m0 * lda;
    __global const half *a1 = x + (long)min(m0 + 1, M - 1) * lda;
    __global const half *a2 = x + (long)min(m0 + 2, M - 1) * lda;
    __global const half *a3 = x + (long)min(m0 + 3, M - 1) * lda;
    for (int kb = 0; kb < K; kb += 8) {
        float8 x0 = convert_float8(vload8(0, a0 + kb)), x1 = convert_float8(vload8(0, a1 + kb));
        float8 x2 = convert_float8(vload8(0, a2 + kb)), x3 = convert_float8(vload8(0, a3 + kb));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}

// convh5: no loop-carried tap state: the element offset of step kb is recomputed from kb (tap = kb / IC, row / column
// of the tap from tap / KW) so the live per-fibre state is the gemm8 set (4 row pointers, kb, accumulators); the
// divisions use uniform kernel arguments (shared registers)
__kernel void convh5(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0) BASE(1) BASE(2) BASE(3)
    __global const half *q0 = x + base0, *q1 = x + base1, *q2 = x + base2, *q3 = x + base3;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int KT = KH * KW * IC;
    for (int kb = 0; kb < KT; kb += 8) {
        uint tap = (uint)kb / (uint)IC, th = tap / (uint)KW;
        int o = kb + (int)th * (DH * IWp * IC - KW * IC) + (int)(tap - th * KW) * (DW - 1) * IC;
        float8 x0 = convert_float8(vload8(0, q0 + o)), x1 = convert_float8(vload8(0, q1 + o));
        float8 x2 = convert_float8(vload8(0, q2 + o)), x3 = convert_float8(vload8(0, q3 + o));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}

// convh6: 32-bit row offsets in units of 8 halves (vload8(index, x)): no 64-bit row pointers; nested tap loops
__kernel void convh6(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0) BASE(1) BASE(2) BASE(3)
    int i0 = base0 >> 3, i1 = base1 >> 3, i2 = base2 >> 3, i3 = base3 >> 3;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int IC8 = IC >> 3, tapj = (DW - 1) * IC8, rowj = (DH * IWp - KW * DW) * IC8;
    int kb = 0, o = 0;
    for (int kh = 0; kh < KH; kh++, o += rowj)
        for (int kw = 0; kw < KW; kw++, o += tapj)
            for (int ic = 0; ic < IC8; ic++, o++, kb += 8) {
                float8 x0 = convert_float8(vload8(i0 + o, x)), x1 = convert_float8(vload8(i1 + o, x));
                float8 x2 = convert_float8(vload8(i2 + o, x)), x3 = convert_float8(vload8(i3 + o, x));
                MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
            }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}
// convh7: convh6 with the four pixels' offsets as base + j * SW * IC8 (one live offset; the 4 pixels of a work-item lie
// in one output row when OW % 4 == 0, which the host checks: ROWQ)
__kernel void convh7(__global const half *x, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW)
{
    int nx = (int)get_global_id(0), p0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    const int P = OH * OW, IWp = IW + 2 * PW;
    if (n0 >= OC || p0 >= P) return;
    BASE(0)
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    const int IC8 = IC >> 3, ps = SW * IC8, tapj = (DW - 1) * IC8, rowj = (DH * IWp - KW * DW) * IC8;
    int kb = 0, o = base0 >> 3;
    for (int kh = 0; kh < KH; kh++, o += rowj)
        for (int kw = 0; kw < KW; kw++, o += tapj)
            for (int ic = 0; ic < IC8; ic++, o++, kb += 8) {
                float8 x0 = convert_float8(vload8(o, x)), x1 = convert_float8(vload8(o + ps, x));
                float8 x2 = convert_float8(vload8(o + 2 * ps, x)), x3 = convert_float8(vload8(o + 3 * ps, x));
                MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
            }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}
