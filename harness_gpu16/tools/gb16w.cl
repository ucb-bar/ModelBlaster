/* gb16t.cl: as gb16.cl with the transposed (coalesced) weight layout: n along x, k along y; layers stacked along y.
 * V 44: texel (x = n/4, y = l*K/2 + k/2) = W[n..n+4][k..k+2] (k-major pairs); V 48: texel (x = n/8, y = l*K + k) = W[n..n+8][k].
 * PF 1: software pipeline, the next k-block's texels are loaded before the current block's FMAs. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef PF
#define PF 0
#endif
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define MAD4(a, w, acc) acc = mad((float4)(a), w, acc)
#define TX(x, y) as_half8(read_imageui(img, smp, (int2)(x, y)))
__kernel void k_gemm(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    const int K = KK, N = NN, L = LL;
    __local half A[16 * KK];
    int lid = get_local_id(0), ls = get_local_size(0);
    for (int i = lid; i < 16 * K; i += ls) A[i] = (half)(in[i] * 0.01f);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < n; it++)
    for (int l = 0; l < L; l++) {
#if V == 44
        const int NG = N / 4, NT = 4 * NG;
        for (int t = get_global_id(0); t < NT; t += get_global_size(0)) {
            int rg = t / NG, cg = t % NG, y0 = l * K / 2;
            float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            __local const half *a = A + rg * 4 * K;
#if PF
            half8 n0 = TX(cg, y0), n1 = TX(cg, y0 + 1), n2 = TX(cg, y0 + 2), n3 = TX(cg, y0 + 3);
#endif
            for (int kb = 0; kb < K / 8; kb++) {
                int y = y0 + kb * 4;
#if PF
                half8 h0 = n0, h1 = n1, h2 = n2, h3 = n3;
                int yn = kb + 1 < K / 8 ? y + 4 : y;
                n0 = TX(cg, yn); n1 = TX(cg, yn + 1); n2 = TX(cg, yn + 2); n3 = TX(cg, yn + 3);
#else
                half8 h0 = TX(cg, y), h1 = TX(cg, y + 1), h2 = TX(cg, y + 2), h3 = TX(cg, y + 3);
#endif
                float8 w0 = convert_float8(h0), w1 = convert_float8(h1), w2 = convert_float8(h2), w3 = convert_float8(h3);
#define ROW(r, c) { float8 x = convert_float8(vload8(kb, a + (r) * K)); \
    MAD4(x.s0, w0.lo, c); MAD4(x.s1, w0.hi, c); MAD4(x.s2, w1.lo, c); MAD4(x.s3, w1.hi, c); \
    MAD4(x.s4, w2.lo, c); MAD4(x.s5, w2.hi, c); MAD4(x.s6, w3.lo, c); MAD4(x.s7, w3.hi, c); }
                ROW(0, c0) ROW(1, c1) ROW(2, c2) ROW(3, c3)
            }
            __global float4 *o = (__global float4 *)(out + (rg * 4) * N + cg * 4);
            o[0] = c0; o[N / 4] = c1; o[2 * N / 4] = c2; o[3 * N / 4] = c3;
        }
#elif V == 48
        const int NG = N / 8, NT = 4 * NG;
        for (int t = get_global_id(0); t < NT; t += get_global_size(0)) {
            int rg = t / NG, cg = t % NG, y0 = l * K;
            float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            __local const half *a = A + rg * 4 * K;
            for (int kb = 0; kb < K / 8; kb++) {
                float8 x0 = convert_float8(vload8(kb, a)), x1 = convert_float8(vload8(kb, a + K));
                float8 x2 = convert_float8(vload8(kb, a + 2 * K)), x3 = convert_float8(vload8(kb, a + 3 * K));
#define KST(j, s) { float8 w = convert_float8(TX(cg, y0 + kb * 8 + j)); \
    c0 = mad((float8)(x0.s), w, c0); c1 = mad((float8)(x1.s), w, c1); c2 = mad((float8)(x2.s), w, c2); c3 = mad((float8)(x3.s), w, c3); }
                KST(0, s0) KST(1, s1) KST(2, s2) KST(3, s3) KST(4, s4) KST(5, s5) KST(6, s6) KST(7, s7)
            }
            __global float8 *o = (__global float8 *)(out + (rg * 4) * N + cg * 8);
            o[0] = c0; o[N / 8] = c1; o[2 * N / 8] = c2; o[3 * N / 8] = c3;
        }
#endif
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}
