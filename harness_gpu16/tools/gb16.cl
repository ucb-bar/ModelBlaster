/* gb16.cl: one-work-group M = 16 GEMM tiles (persistent-kernel building block). C[16][N] = A[16][K] W^T, A half in local
 * memory, W fp16 in an RGBA_UINT32 image, fp32 accumulation, L layers of distinct weights stacked in the image.
 * V 44: 4 x 4 tile, texel (x = k/2, y = n/4) = W[n..n+4][k..k+2] (k-major pairs)
 * V 48: 4 x 8 tile, texel (x = k,   y = n/8) = W[n..n+8][k]
 * V 84: 8 x 4 tile, layout as 44.  V 164: 16 x 4 tile (uniform A). */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef V
#define V 44
#endif
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define MAD4(a, w, acc) acc = mad((float4)(a), w, acc)
__kernel void k_gemm(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    const int K = KK, N = NN, L = LL;
    __local half A[16 * KK];
    int lid = get_local_id(0), ls = get_local_size(0);
    for (int i = lid; i < 16 * K; i += ls) A[i] = (half)(in[i] * 0.01f);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < n; it++)
    for (int l = 0; l < L; l++) {
#if V == 44 || V == 84 || V == 164
#if V == 44
#define TR 4
#elif V == 84
#define TR 8
#else
#define TR 16
#endif
        const int NG = N / 4, NT = (16 / TR) * NG;
        for (int t = lid; t < NT; t += ls) {
            int rg = t / NG, cg = t % NG, y = l * NG + cg;
            float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if TR >= 8
            float4 c4 = 0, c5 = 0, c6 = 0, c7 = 0;
#endif
#if TR >= 16
            float4 c8 = 0, c9 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;
#endif
            __local const half *a = A + rg * TR * K;
            for (int kb = 0; kb < K / 8; kb++) {
                float8 w0 = convert_float8(as_half8(read_imageui(img, smp, (int2)(kb * 4 + 0, y))));
                float8 w1 = convert_float8(as_half8(read_imageui(img, smp, (int2)(kb * 4 + 1, y))));
                float8 w2 = convert_float8(as_half8(read_imageui(img, smp, (int2)(kb * 4 + 2, y))));
                float8 w3 = convert_float8(as_half8(read_imageui(img, smp, (int2)(kb * 4 + 3, y))));
#define ROW(r, c) { float8 x = convert_float8(vload8(kb, a + (r) * K)); \
    MAD4(x.s0, w0.lo, c); MAD4(x.s1, w0.hi, c); MAD4(x.s2, w1.lo, c); MAD4(x.s3, w1.hi, c); \
    MAD4(x.s4, w2.lo, c); MAD4(x.s5, w2.hi, c); MAD4(x.s6, w3.lo, c); MAD4(x.s7, w3.hi, c); }
                ROW(0, c0) ROW(1, c1) ROW(2, c2) ROW(3, c3)
#if TR >= 8
                ROW(4, c4) ROW(5, c5) ROW(6, c6) ROW(7, c7)
#endif
#if TR >= 16
                ROW(8, c8) ROW(9, c9) ROW(10, c10) ROW(11, c11) ROW(12, c12) ROW(13, c13) ROW(14, c14) ROW(15, c15)
#endif
            }
            __global float4 *o = (__global float4 *)(out + (rg * TR) * N + cg * 4);
            o[0] = c0; o[N / 4] = c1; o[2 * N / 4] = c2; o[3 * N / 4] = c3;
#if TR >= 8
            o[4 * N / 4] = c4; o[5 * N / 4] = c5; o[6 * N / 4] = c6; o[7 * N / 4] = c7;
#endif
#if TR >= 16
            o += 8 * N / 4; o[0] = c8; o[N / 4] = c9; o[2 * N / 4] = c10; o[3 * N / 4] = c11;
            o[4 * N / 4] = c12; o[5 * N / 4] = c13; o[6 * N / 4] = c14; o[7 * N / 4] = c15;
#endif
        }
#elif V == 48
        const int NG = N / 8, NT = 4 * NG;
        for (int t = lid; t < NT; t += ls) {
            int rg = t / NG, cg = t % NG, y = l * NG + cg;
            float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            __local const half *a = A + rg * 4 * K;
            for (int kb = 0; kb < K / 8; kb++) {
                float8 x0 = convert_float8(vload8(kb, a)), x1 = convert_float8(vload8(kb, a + K));
                float8 x2 = convert_float8(vload8(kb, a + 2 * K)), x3 = convert_float8(vload8(kb, a + 3 * K));
#define KST(j, s) { float8 w = convert_float8(as_half8(read_imageui(img, smp, (int2)(kb * 8 + j, y)))); \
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
