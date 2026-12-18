/* gb16u.cl: V44 transposed layout (texel (x = n/4, y = l*K/2 + k/2)), ILP variants:
 * KO 1: k-outer order (4 independent row chains per step); ACC2 1: two accumulator sets (even / odd k pairs);
 * PF 1: next block's texels early; PFA 1: next block's A rows early; HM 1: half products (a*w in half4), fp32 accumulate. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef PF
#define PF 0
#endif
#ifndef PFA
#define PFA 0
#endif
#ifndef KO
#define KO 0
#endif
#ifndef ACC2
#define ACC2 0
#endif
#ifndef GA
#define GA 0
#endif
#ifndef HM
#define HM 0
#endif
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define TX(x, y) as_half8(read_imageui(img, smp, (int2)(x, y)))
#if HM == 1
#define MADH(a, w, acc) acc += convert_float4((half4)(a) * (w))
#else
#define MADH(a, w, acc) acc = mad((float4)(a), w, acc)
#endif
__kernel void k_gemm(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    const int K = KK, N = NN, L = LL;
    __local half A[16 * KK];
    int lid = get_local_id(0), ls = get_local_size(0);
    for (int i = lid; i < 16 * K; i += ls) A[i] = (half)(in[i] * 0.01f);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < n; it++)
    for (int l = 0; l < L; l++) {
        const int NG = N / 4, NT = 4 * NG;
        for (int t = get_global_id(0); t < NT; t += get_global_size(0)) {
            int rg = t / NG, cg = t % NG, y0 = l * K / 2;
            float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if ACC2
            float4 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#else
#define d0 c0
#define d1 c1
#define d2 c2
#define d3 c3
#endif
#if GA
            __global const half *a = (__global const half *)in + rg * 4 * K;
#else
            __local const half *a = A + rg * 4 * K;
#endif
#if PF
            half8 n0 = TX(cg, y0), n1 = TX(cg, y0 + 1), n2 = TX(cg, y0 + 2), n3 = TX(cg, y0 + 3);
#endif
#if PFA
            half8 m0 = vload8(0, a), m1 = vload8(0, a + K), m2 = vload8(0, a + 2 * K), m3 = vload8(0, a + 3 * K);
#endif
            for (int kb = 0; kb < K / 8; kb++) {
                int y = y0 + kb * 4;
                int kn = kb + 1 < K / 8 ? kb + 1 : kb;
#if PF
                half8 h0 = n0, h1 = n1, h2 = n2, h3 = n3;
                n0 = TX(cg, y0 + kn * 4); n1 = TX(cg, y0 + kn * 4 + 1); n2 = TX(cg, y0 + kn * 4 + 2); n3 = TX(cg, y0 + kn * 4 + 3);
#else
                half8 h0 = TX(cg, y), h1 = TX(cg, y + 1), h2 = TX(cg, y + 2), h3 = TX(cg, y + 3);
#endif
#if PFA
                half8 g0 = m0, g1 = m1, g2 = m2, g3 = m3;
                m0 = vload8(kn, a); m1 = vload8(kn, a + K); m2 = vload8(kn, a + 2 * K); m3 = vload8(kn, a + 3 * K);
#else
                half8 g0 = vload8(kb, a), g1 = vload8(kb, a + K), g2 = vload8(kb, a + 2 * K), g3 = vload8(kb, a + 3 * K);
#endif
#if HM
                half8 w0 = h0, w1 = h1, w2 = h2, w3 = h3; half8 x0 = g0, x1 = g1, x2 = g2, x3 = g3;
#else
                float8 w0 = convert_float8(h0), w1 = convert_float8(h1), w2 = convert_float8(h2), w3 = convert_float8(h3);
                float8 x0 = convert_float8(g0), x1 = convert_float8(g1), x2 = convert_float8(g2), x3 = convert_float8(g3);
#endif
#if HM == 8
#define ROWH(x, C) { half4 p = (half4)(x.s0) * w0.lo; p = mad((half4)(x.s1), w0.hi, p); p = mad((half4)(x.s2), w1.lo, p); \
    p = mad((half4)(x.s3), w1.hi, p); p = mad((half4)(x.s4), w2.lo, p); p = mad((half4)(x.s5), w2.hi, p); \
    p = mad((half4)(x.s6), w3.lo, p); p = mad((half4)(x.s7), w3.hi, p); C += convert_float4(p); }
                ROWH(x0, c0) ROWH(x1, c1) ROWH(x2, c2) ROWH(x3, c3)
#elif KO
#define KS(s, w, A0, A1, A2, A3) MADH(x0.s, w, A0); MADH(x1.s, w, A1); MADH(x2.s, w, A2); MADH(x3.s, w, A3);
                KS(s0, w0.lo, c0, c1, c2, c3) KS(s1, w0.hi, d0, d1, d2, d3) KS(s2, w1.lo, c0, c1, c2, c3) KS(s3, w1.hi, d0, d1, d2, d3)
                KS(s4, w2.lo, c0, c1, c2, c3) KS(s5, w2.hi, d0, d1, d2, d3) KS(s6, w3.lo, c0, c1, c2, c3) KS(s7, w3.hi, d0, d1, d2, d3)
#else
#define ROW(x, C, D) MADH(x.s0, w0.lo, C); MADH(x.s1, w0.hi, D); MADH(x.s2, w1.lo, C); MADH(x.s3, w1.hi, D); \
    MADH(x.s4, w2.lo, C); MADH(x.s5, w2.hi, D); MADH(x.s6, w3.lo, C); MADH(x.s7, w3.hi, D);
                ROW(x0, c0, d0) ROW(x1, c1, d1) ROW(x2, c2, d2) ROW(x3, c3, d3)
#endif
            }
#if ACC2
            c0 += d0; c1 += d1; c2 += d2; c3 += d3;
#endif
            __global float4 *o = (__global float4 *)(out + (rg * 4) * N + cg * 4);
            o[0] = c0; o[N / 4] = c1; o[2 * N / 4] = c2; o[3 * N / 4] = c3;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}
