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

//@@ gemm8
// C[M,N] = A[M,K] (lda) * W + bias: W packed as an RGBA-float image holding 8 halves per texel, texel (n/8, k) =
// W[n..n+7][k] (rows k >= K are zero, so the last 8-step may read A past K: those products are 0). One work-item =
// 4 rows x 8 columns, A read 8 k at a time (vload8), fp32 accumulators. Measured on the A623 (tools/gbench.c,
// 1024^3): 137 GFLOP/s vs 70 for the buffer-B seed (gemm); 8-row tiles, local-memory A tiles, A as an image and
// 4-halves texels were all slower (register pressure / load issue rate; docs in README.md "GEMM").
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
#ifndef RELU
#define RELU 0
#endif
#ifdef NXW
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx + ((y) >> 14) * NXW, (y) & 16383))))
#else
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx, (y)))))
#endif
#define MKS(q) f = RB8(k + q); c0 = mad((float8)(x0.s##q), f, c0); c1 = mad((float8)(x1.s##q), f, c1); \
    c2 = mad((float8)(x2.s##q), f, c2); c3 = mad((float8)(x3.s##q), f, c3);
#define ST8(R, Cr) if (m0 + R < M) { float8 v = Cr + bv; if (RELU) v = fmax(v, 0.0f); \
    __global U0 *yo = C + (long)(m0 + R) * ldc + n0; \
    if (n0 + 8 <= N) vstore8(CVT8(U0)(v), 0, yo); \
    else { float t[8]; vstore8(v, 0, t); for (int j = 0; j < N - n0; j++) yo[j] = (U0)t[j]; } }
__kernel void gemm8(__global const T0 *A, __read_only image2d_t B, __global U0 *C, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    __global const T0 *a0 = A + (long)m0 * lda;
    __global const T0 *a1 = A + (long)min(m0 + 1, M - 1) * lda;
    __global const T0 *a2 = A + (long)min(m0 + 2, M - 1) * lda;
    __global const T0 *a3 = A + (long)min(m0 + 3, M - 1) * lda;
    for (int k = 0; k < K; k += 8) {
        float8 x0 = convert_float8(vload8(0, a0 + k)), x1 = convert_float8(vload8(0, a1 + k));
        float8 x2 = convert_float8(vload8(0, a2 + k)), x3 = convert_float8(vload8(0, a3 + k));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    float8 bv = vload8(0, bias + n0);
    ST8(0, c0) ST8(1, c1) ST8(2, c2) ST8(3, c3)
}

