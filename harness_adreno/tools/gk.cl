// GEMM variants for gbench (C[M,N] = A[M,K] W[N,K]^T, half in / out, fp32 accumulation unless ACCH)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

// v0: aocl gemm (buffer B [K][Np]), 4 x 8
#define ROW(C, X) C = mad((float8)(X.s0), f0, C); C = mad((float8)(X.s1), f1, C); C = mad((float8)(X.s2), f2, C); C = mad((float8)(X.s3), f3, C);
__kernel void g_buf48(__global const half *A, __global const half *B, __global half *Cm, __global const float *bias,
                      int M, int K, int N, int lda, int ldb, int ldc)
{
    int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    __global const half *a0 = A + m0 * lda, *a1 = A + min(m0 + 1, M - 1) * lda, *a2 = A + min(m0 + 2, M - 1) * lda, *a3 = A + min(m0 + 3, M - 1) * lda;
    for (int k = 0; k + 4 <= K; k += 4) {
        __global const half *bp = B + k * ldb + n0;
        float8 f0 = convert_float8(vload8(0, bp)), f1 = convert_float8(vload8(0, bp + ldb)), f2 = convert_float8(vload8(0, bp + 2 * ldb)), f3 = convert_float8(vload8(0, bp + 3 * ldb));
        float4 x0 = convert_float4(vload4(0, a0 + k)), x1 = convert_float4(vload4(0, a1 + k)), x2 = convert_float4(vload4(0, a2 + k)), x3 = convert_float4(vload4(0, a3 + k));
        ROW(c0, x0) ROW(c1, x1) ROW(c2, x2) ROW(c3, x3)
    }
    if (m0 < M) vstore8(convert_half8(c0), 0, Cm + m0 * ldc + n0);
    if (m0 + 1 < M) vstore8(convert_half8(c1), 0, Cm + (m0 + 1) * ldc + n0);
    if (m0 + 2 < M) vstore8(convert_half8(c2), 0, Cm + (m0 + 2) * ldc + n0);
    if (m0 + 3 < M) vstore8(convert_half8(c3), 0, Cm + (m0 + 3) * ldc + n0);
}

// v1: B as image (texel (n/4, k)), TM rows x 8 columns per work-item
#ifndef TMR
#define TMR 4
#endif
#ifdef ACCH
typedef half8 acc8; typedef half4 in4;
#define CV8(x) (x)
#define CV4(x) (x)
#define OUT8(x) (x)
#else
typedef float8 acc8; typedef float4 in4;
#define CV8(x) convert_float8(x)
#define CV4(x) convert_float4(x)
#define OUT8(x) convert_half8(x)
#endif
__kernel void g_ikn(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0) * 2, m0 = get_global_id(1) * TMR;
    if (nx * 4 >= N || m0 >= M) return;
    acc8 c[TMR];
    for (int i = 0; i < TMR; i++) c[i] = 0;
    __global const half *ar[TMR];
    for (int i = 0; i < TMR; i++) ar[i] = A + min(m0 + i, M - 1) * lda;
    for (int k = 0; k < K; k += 4) {
        acc8 f0 = CV8((half8)(read_imageh(B, smp, (int2)(nx, k)), read_imageh(B, smp, (int2)(nx + 1, k))));
        acc8 f1 = CV8((half8)(read_imageh(B, smp, (int2)(nx, k + 1)), read_imageh(B, smp, (int2)(nx + 1, k + 1))));
        acc8 f2 = CV8((half8)(read_imageh(B, smp, (int2)(nx, k + 2)), read_imageh(B, smp, (int2)(nx + 1, k + 2))));
        acc8 f3 = CV8((half8)(read_imageh(B, smp, (int2)(nx, k + 3)), read_imageh(B, smp, (int2)(nx + 1, k + 3))));
        for (int i = 0; i < TMR; i++) {
            in4 x = CV4(vload4(0, ar[i] + k));
            c[i] = mad((acc8)(x.s0), f0, c[i]); c[i] = mad((acc8)(x.s1), f1, c[i]);
            c[i] = mad((acc8)(x.s2), f2, c[i]); c[i] = mad((acc8)(x.s3), f3, c[i]);
        }
    }
    for (int i = 0; i < TMR; i++) if (m0 + i < M) vstore8(OUT8(c[i]), 0, Cm + (m0 + i) * ldc + nx * 4);
}

// v2: B as image (texel (k/4, n)) = W[n][k..k+3]; TMR rows x TNC columns, dot products of 4
#ifndef TNC
#define TNC 4
#endif
__kernel void g_ink(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int n0 = get_global_id(0) * TNC, m0 = get_global_id(1) * TMR;
    if (n0 >= N || m0 >= M) return;
    float c[TMR][TNC];
    for (int i = 0; i < TMR; i++) for (int j = 0; j < TNC; j++) c[i][j] = 0;
    __global const half *ar[TMR];
    for (int i = 0; i < TMR; i++) ar[i] = A + min(m0 + i, M - 1) * lda;
    for (int k = 0; k < K; k += 4) {
        float4 b[TNC];
        for (int j = 0; j < TNC; j++) b[j] = convert_float4(read_imageh(B, smp, (int2)(k >> 2, n0 + j)));
        for (int i = 0; i < TMR; i++) {
            float4 x = convert_float4(vload4(0, ar[i] + k));
            for (int j = 0; j < TNC; j++) c[i][j] += dot(x, b[j]);
        }
    }
    for (int i = 0; i < TMR; i++) if (m0 + i < M) for (int j = 0; j < TNC; j++) if (n0 + j < N) Cm[(m0 + i) * ldc + n0 + j] = (half)c[i][j];
}

// v3: B image (n/4, k), explicit 4 x 8 tile, one k at a time
#define MAC8(Cv, a, f) Cv = mad((float8)(a), f, Cv);
__kernel void g_ikn48(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                      int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0) * 2, m0 = get_global_id(1) * 4;
    if (nx * 4 >= N || m0 >= M) return;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    __global const half *a0 = A + m0 * lda, *a1 = A + min(m0 + 1, M - 1) * lda, *a2 = A + min(m0 + 2, M - 1) * lda, *a3 = A + min(m0 + 3, M - 1) * lda;
    for (int k = 0; k < K; k += 4) {
        float4 x0 = convert_float4(vload4(0, a0 + k)), x1 = convert_float4(vload4(0, a1 + k)), x2 = convert_float4(vload4(0, a2 + k)), x3 = convert_float4(vload4(0, a3 + k));
        float8 f;
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k)), read_imageh(B, smp, (int2)(nx + 1, k))));
        MAC8(c0, x0.s0, f) MAC8(c1, x1.s0, f) MAC8(c2, x2.s0, f) MAC8(c3, x3.s0, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 1)), read_imageh(B, smp, (int2)(nx + 1, k + 1))));
        MAC8(c0, x0.s1, f) MAC8(c1, x1.s1, f) MAC8(c2, x2.s1, f) MAC8(c3, x3.s1, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 2)), read_imageh(B, smp, (int2)(nx + 1, k + 2))));
        MAC8(c0, x0.s2, f) MAC8(c1, x1.s2, f) MAC8(c2, x2.s2, f) MAC8(c3, x3.s2, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 3)), read_imageh(B, smp, (int2)(nx + 1, k + 3))));
        MAC8(c0, x0.s3, f) MAC8(c1, x1.s3, f) MAC8(c2, x2.s3, f) MAC8(c3, x3.s3, f)
    }
    if (m0 < M) vstore8(convert_half8(c0), 0, Cm + m0 * ldc + nx * 4);
    if (m0 + 1 < M) vstore8(convert_half8(c1), 0, Cm + (m0 + 1) * ldc + nx * 4);
    if (m0 + 2 < M) vstore8(convert_half8(c2), 0, Cm + (m0 + 2) * ldc + nx * 4);
    if (m0 + 3 < M) vstore8(convert_half8(c3), 0, Cm + (m0 + 3) * ldc + nx * 4);
}
// v4: buffer B, one k at a time, 4 x 8
__kernel void g_buf48b(__global const half *A, __global const half *B, __global half *Cm, __global const float *bias,
                       int M, int K, int N, int lda, int ldb, int ldc)
{
    int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    __global const half *a0 = A + m0 * lda, *a1 = A + min(m0 + 1, M - 1) * lda, *a2 = A + min(m0 + 2, M - 1) * lda, *a3 = A + min(m0 + 3, M - 1) * lda;
    __global const half *bp = B + n0;
    for (int k = 0; k < K; k += 4) {
        float4 x0 = convert_float4(vload4(0, a0 + k)), x1 = convert_float4(vload4(0, a1 + k)), x2 = convert_float4(vload4(0, a2 + k)), x3 = convert_float4(vload4(0, a3 + k));
        float8 f;
        f = convert_float8(vload8(0, bp)); bp += ldb; MAC8(c0, x0.s0, f) MAC8(c1, x1.s0, f) MAC8(c2, x2.s0, f) MAC8(c3, x3.s0, f)
        f = convert_float8(vload8(0, bp)); bp += ldb; MAC8(c0, x0.s1, f) MAC8(c1, x1.s1, f) MAC8(c2, x2.s1, f) MAC8(c3, x3.s1, f)
        f = convert_float8(vload8(0, bp)); bp += ldb; MAC8(c0, x0.s2, f) MAC8(c1, x1.s2, f) MAC8(c2, x2.s2, f) MAC8(c3, x3.s2, f)
        f = convert_float8(vload8(0, bp)); bp += ldb; MAC8(c0, x0.s3, f) MAC8(c1, x1.s3, f) MAC8(c2, x2.s3, f) MAC8(c3, x3.s3, f)
    }
    if (m0 < M) vstore8(convert_half8(c0), 0, Cm + m0 * ldc + n0);
    if (m0 + 1 < M) vstore8(convert_half8(c1), 0, Cm + (m0 + 1) * ldc + n0);
    if (m0 + 2 < M) vstore8(convert_half8(c2), 0, Cm + (m0 + 2) * ldc + n0);
    if (m0 + 3 < M) vstore8(convert_half8(c3), 0, Cm + (m0 + 3) * ldc + n0);
}
// v5: buffer B, half arithmetic products, 4 x 8, one k at a time (upper bound probe; numerics not the contract)
__kernel void g_buf48h(__global const half *A, __global const half *B, __global half *Cm, __global const float *bias,
                       int M, int K, int N, int lda, int ldb, int ldc)
{
    int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    __global const half *a0 = A + m0 * lda, *a1 = A + min(m0 + 1, M - 1) * lda, *a2 = A + min(m0 + 2, M - 1) * lda, *a3 = A + min(m0 + 3, M - 1) * lda;
    __global const half *bp = B + n0;
    for (int k = 0; k < K; k += 4) {
        half4 x0 = vload4(0, a0 + k), x1 = vload4(0, a1 + k), x2 = vload4(0, a2 + k), x3 = vload4(0, a3 + k);
        half8 f;
        f = vload8(0, bp); bp += ldb; c0 = mad((half8)x0.s0, f, c0); c1 = mad((half8)x1.s0, f, c1); c2 = mad((half8)x2.s0, f, c2); c3 = mad((half8)x3.s0, f, c3);
        f = vload8(0, bp); bp += ldb; c0 = mad((half8)x0.s1, f, c0); c1 = mad((half8)x1.s1, f, c1); c2 = mad((half8)x2.s1, f, c2); c3 = mad((half8)x3.s1, f, c3);
        f = vload8(0, bp); bp += ldb; c0 = mad((half8)x0.s2, f, c0); c1 = mad((half8)x1.s2, f, c1); c2 = mad((half8)x2.s2, f, c2); c3 = mad((half8)x3.s2, f, c3);
        f = vload8(0, bp); bp += ldb; c0 = mad((half8)x0.s3, f, c0); c1 = mad((half8)x1.s3, f, c1); c2 = mad((half8)x2.s3, f, c2); c3 = mad((half8)x3.s3, f, c3);
    }
    if (m0 < M) vstore8(c0, 0, Cm + m0 * ldc + n0);
    if (m0 + 1 < M) vstore8(c1, 0, Cm + (m0 + 1) * ldc + n0);
    if (m0 + 2 < M) vstore8(c2, 0, Cm + (m0 + 2) * ldc + n0);
    if (m0 + 3 < M) vstore8(c3, 0, Cm + (m0 + 3) * ldc + n0);
}

// v6: generic TM x (4*TX) tile, B image (n/4, k) half (or float with BF), explicit macro unrolling
#ifndef TX
#define TX 2
#endif
#ifdef BF
#define RDB(x, y) read_imagef(B, smp, (int2)(x, y))
#else
#define RDB(x, y) convert_float4(read_imageh(B, smp, (int2)(x, y)))
#endif
#define FOR_TM(X) X(0) X(1) X(2) X(3) EXTRA_TM(X)
#if TMR == 8
#define EXTRA_TM(X) X(4) X(5) X(6) X(7)
#elif TMR == 6
#define EXTRA_TM(X) X(4) X(5)
#else
#define EXTRA_TM(X)
#endif
#define DECL(i) float4 c##i##_0 = 0, c##i##_1 = 0, c##i##_2 = 0, c##i##_3 = 0; __global const half *a##i = A + min(m0 + i, M - 1) * lda;
#define LDA(i) float4 x##i = convert_float4(vload4(0, a##i + k));
#define M1(i, kk, t) c##i##_##t = mad((float4)(x##i.s##kk), b##t, c##i##_##t);
#if TX == 1
#define MACK(i, kk) M1(i, kk, 0)
#define LDBK(kk) float4 b0 = RDB(nx, k + kk);
#elif TX == 2
#define MACK(i, kk) M1(i, kk, 0) M1(i, kk, 1)
#define LDBK(kk) float4 b0 = RDB(nx, k + kk), b1 = RDB(nx + 1, k + kk);
#else
#define MACK(i, kk) M1(i, kk, 0) M1(i, kk, 1) M1(i, kk, 2) M1(i, kk, 3)
#define LDBK(kk) float4 b0 = RDB(nx, k + kk), b1 = RDB(nx + 1, k + kk), b2 = RDB(nx + 2, k + kk), b3 = RDB(nx + 3, k + kk);
#endif
#define MK0(i) MACK(i, 0)
#define MK1(i) MACK(i, 1)
#define MK2(i) MACK(i, 2)
#define MK3(i) MACK(i, 3)
#define STO(i) if (m0 + i < M) { __global half *yo = Cm + (m0 + i) * ldc + nx * 4; vstore4(convert_half4(c##i##_0), 0, yo); \
    if (TX > 1) vstore4(convert_half4(c##i##_1), 1, yo); if (TX > 2) { vstore4(convert_half4(c##i##_2), 2, yo); vstore4(convert_half4(c##i##_3), 3, yo); } }
__kernel void g_gen(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0) * TX, m0 = get_global_id(1) * TMR;
    if (nx * 4 >= N || m0 >= M) return;
    FOR_TM(DECL)
    for (int k = 0; k < K; k += 4) {
        FOR_TM(LDA)
        { LDBK(0) FOR_TM(MK0) }
        { LDBK(1) FOR_TM(MK1) }
        { LDBK(2) FOR_TM(MK2) }
        { LDBK(3) FOR_TM(MK3) }
    }
    FOR_TM(STO)
}

// v7: A as image1d_buffer (texel = 4 consecutive k of one row), B image (n/4, k), 4 x 8
__kernel void g_a1(__read_only image1d_buffer_t A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                   int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0) * 2, m0 = get_global_id(1) * 4;
    if (nx * 4 >= N || m0 >= M) return;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int K4 = K >> 2;
    int r0 = m0 * K4, r1 = min(m0 + 1, M - 1) * K4, r2 = min(m0 + 2, M - 1) * K4, r3 = min(m0 + 3, M - 1) * K4;
    for (int k = 0; k < K; k += 4) {
        int kq = k >> 2;
        float4 x0 = convert_float4(read_imageh(A, r0 + kq)), x1 = convert_float4(read_imageh(A, r1 + kq));
        float4 x2 = convert_float4(read_imageh(A, r2 + kq)), x3 = convert_float4(read_imageh(A, r3 + kq));
        float8 f;
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k)), read_imageh(B, smp, (int2)(nx + 1, k))));
        MAC8(c0, x0.s0, f) MAC8(c1, x1.s0, f) MAC8(c2, x2.s0, f) MAC8(c3, x3.s0, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 1)), read_imageh(B, smp, (int2)(nx + 1, k + 1))));
        MAC8(c0, x0.s1, f) MAC8(c1, x1.s1, f) MAC8(c2, x2.s1, f) MAC8(c3, x3.s1, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 2)), read_imageh(B, smp, (int2)(nx + 1, k + 2))));
        MAC8(c0, x0.s2, f) MAC8(c1, x1.s2, f) MAC8(c2, x2.s2, f) MAC8(c3, x3.s2, f)
        f = convert_float8((half8)(read_imageh(B, smp, (int2)(nx, k + 3)), read_imageh(B, smp, (int2)(nx + 1, k + 3))));
        MAC8(c0, x0.s3, f) MAC8(c1, x1.s3, f) MAC8(c2, x2.s3, f) MAC8(c3, x3.s3, f)
    }
    if (m0 < M) vstore8(convert_half8(c0), 0, Cm + m0 * ldc + nx * 4);
    if (m0 + 1 < M) vstore8(convert_half8(c1), 0, Cm + (m0 + 1) * ldc + nx * 4);
    if (m0 + 2 < M) vstore8(convert_half8(c2), 0, Cm + (m0 + 2) * ldc + nx * 4);
    if (m0 + 3 < M) vstore8(convert_half8(c3), 0, Cm + (m0 + 3) * ldc + nx * 4);
}
// v8: ALU probe: v3's arithmetic with no loads in the loop (register values perturbed per iteration)
__kernel void g_alu(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0) * 2, m0 = get_global_id(1) * 4;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    float4 x0 = (float4)(m0 * 1e-3f), x1 = x0 + 1e-3f, x2 = x0 + 2e-3f, x3 = x0 + 3e-3f;
    float8 f = (float8)(nx * 1e-4f);
    for (int k = 0; k < K; k += 4) {
        MAC8(c0, x0.s0, f) MAC8(c1, x1.s0, f) MAC8(c2, x2.s0, f) MAC8(c3, x3.s0, f)
        f += 1e-7f;
        MAC8(c0, x0.s1, f) MAC8(c1, x1.s1, f) MAC8(c2, x2.s1, f) MAC8(c3, x3.s1, f)
        f += 1e-7f;
        MAC8(c0, x0.s2, f) MAC8(c1, x1.s2, f) MAC8(c2, x2.s2, f) MAC8(c3, x3.s2, f)
        f += 1e-7f;
        MAC8(c0, x0.s3, f) MAC8(c1, x1.s3, f) MAC8(c2, x2.s3, f) MAC8(c3, x3.s3, f)
        f += 1e-7f;
    }
    if (m0 < M) vstore8(convert_half8(c0 + c1 + c2 + c3), 0, Cm + m0 * ldc + nx * 4);
}

// v9: B as RGBA float image holding 8 halves per texel (texel (n/8, k)); A vload8 (8 k per load); TMR x 8 tile
#define RB8(x, y) convert_float8(as_half8(read_imagef(B, smp, (int2)(x, y))))
#define DECL8(i) float8 c##i = 0; __global const half *a##i = A + min(m0 + i, M - 1) * lda;
#define LDA8(i) float8 x##i = convert_float8(vload8(0, a##i + k));
#define MK8(i, s) c##i = mad((float8)(x##i.s), f, c##i);
#define MKs0(i) MK8(i, s0)
#define MKs1(i) MK8(i, s1)
#define MKs2(i) MK8(i, s2)
#define MKs3(i) MK8(i, s3)
#define MKs4(i) MK8(i, s4)
#define MKs5(i) MK8(i, s5)
#define MKs6(i) MK8(i, s6)
#define MKs7(i) MK8(i, s7)
#define STO8(i) if (m0 + i < M) vstore8(convert_half8(c##i), 0, Cm + (m0 + i) * ldc + nx * 8);
__kernel void g_t8(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                   int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0), m0 = get_global_id(1) * TMR;
    if (nx * 8 >= N || m0 >= M) return;
    FOR_TM(DECL8)
    for (int k = 0; k < K; k += 8) {
        FOR_TM(LDA8)
        float8 f;
        f = RB8(nx, k);     FOR_TM(MKs0)
        f = RB8(nx, k + 1); FOR_TM(MKs1)
        f = RB8(nx, k + 2); FOR_TM(MKs2)
        f = RB8(nx, k + 3); FOR_TM(MKs3)
        f = RB8(nx, k + 4); FOR_TM(MKs4)
        f = RB8(nx, k + 5); FOR_TM(MKs5)
        f = RB8(nx, k + 6); FOR_TM(MKs6)
        f = RB8(nx, k + 7); FOR_TM(MKs7)
    }
    FOR_TM(STO8)
}
// v10: same, A vload4 / k step 4 (fewer registers)
__kernel void g_t4(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                   int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0), m0 = get_global_id(1) * TMR;
    if (nx * 8 >= N || m0 >= M) return;
    FOR_TM(DECL8)
    for (int k = 0; k < K; k += 4) {
#define LDA4(i) float4 x##i = convert_float4(vload4(0, a##i + k));
        FOR_TM(LDA4)
        float8 f;
        f = RB8(nx, k);     FOR_TM(MKs0)
        f = RB8(nx, k + 1); FOR_TM(MKs1)
        f = RB8(nx, k + 2); FOR_TM(MKs2)
        f = RB8(nx, k + 3); FOR_TM(MKs3)
    }
    FOR_TM(STO8)
}

// v11: A tile in local memory (WG 8 x 16, 64 rows x 16 k per step), B 8-halves texels; 4 x 8 per work-item
#define LDL8(i) float8 x##i = convert_float8(vload8(0, al + (ly * 4 + i) * 16 + kk));
__kernel __attribute__((reqd_work_group_size(8, 16, 1)))
void g_lds(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
           int M, int K, int N, int lda, int ldc)
{
    __local half al[64 * 16];
    int lx = get_local_id(0), ly = get_local_id(1), lid = ly * 8 + lx;
    int nx = get_global_id(0), m0 = get_global_id(1) * 4, mw = get_group_id(1) * 64;
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int lr = lid >> 1, lc = (lid & 1) * 8;                   /* this work-item's A load: row lr, k lc..lc+7 */
    __global const half *ag = A + min(mw + lr, M - 1) * lda + lc;
    for (int k = 0; k < K; k += 16) {
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore8(vload8(0, ag + k), 0, al + lr * 16 + lc);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < 16; kk += 8) {
            LDL8(0) LDL8(1) LDL8(2) LDL8(3)
            float8 f;
            f = RB8(nx, k + kk);     MKs0(0) MKs0(1) MKs0(2) MKs0(3)
            f = RB8(nx, k + kk + 1); MKs1(0) MKs1(1) MKs1(2) MKs1(3)
            f = RB8(nx, k + kk + 2); MKs2(0) MKs2(1) MKs2(2) MKs2(3)
            f = RB8(nx, k + kk + 3); MKs3(0) MKs3(1) MKs3(2) MKs3(3)
            f = RB8(nx, k + kk + 4); MKs4(0) MKs4(1) MKs4(2) MKs4(3)
            f = RB8(nx, k + kk + 5); MKs5(0) MKs5(1) MKs5(2) MKs5(3)
            f = RB8(nx, k + kk + 6); MKs6(0) MKs6(1) MKs6(2) MKs6(3)
            f = RB8(nx, k + kk + 7); MKs7(0) MKs7(1) MKs7(2) MKs7(3)
        }
    }
    if (nx * 8 >= N) return;
    STO8(0) STO8(1) STO8(2) STO8(3)
}
// v12: g_t8 with A kept in half until use (scalar converts), 4 x 8
#define MKh(i, s) c##i = mad((float8)((float)x##i.s), f, c##i);
__kernel void g_t8h(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0), m0 = get_global_id(1) * TMR;
    if (nx * 8 >= N || m0 >= M) return;
    FOR_TM(DECL8)
    for (int k = 0; k < K; k += 8) {
#define LDAh(i) half8 x##i = vload8(0, a##i + k);
        FOR_TM(LDAh)
        float8 f;
#define MH0(i) MKh(i, s0)
#define MH1(i) MKh(i, s1)
#define MH2(i) MKh(i, s2)
#define MH3(i) MKh(i, s3)
#define MH4(i) MKh(i, s4)
#define MH5(i) MKh(i, s5)
#define MH6(i) MKh(i, s6)
#define MH7(i) MKh(i, s7)
        f = RB8(nx, k);     FOR_TM(MH0)
        f = RB8(nx, k + 1); FOR_TM(MH1)
        f = RB8(nx, k + 2); FOR_TM(MH2)
        f = RB8(nx, k + 3); FOR_TM(MH3)
        f = RB8(nx, k + 4); FOR_TM(MH4)
        f = RB8(nx, k + 5); FOR_TM(MH5)
        f = RB8(nx, k + 6); FOR_TM(MH6)
        f = RB8(nx, k + 7); FOR_TM(MH7)
    }
    FOR_TM(STO8)
}

// v13: half arithmetic probes in the g_t8 structure. HACC: half accumulators throughout; else half partial sums over
// the 8 k of a step, added to fp32 accumulators once per step (the MB_ACC_HALF flush-8 scheme)
#define RH8(x, y) as_half8(read_imagef(B, smp, (int2)(x, y)))
__kernel void g_t8x(__global const half *A, __read_only image2d_t B, __global half *Cm, __global const float *bias,
                    int M, int K, int N, int lda, int ldc)
{
    int nx = get_global_id(0), m0 = get_global_id(1) * 4;
    if (nx * 8 >= N || m0 >= M) return;
    __global const half *a0 = A + m0 * lda, *a1 = A + min(m0 + 1, M - 1) * lda, *a2 = A + min(m0 + 2, M - 1) * lda, *a3 = A + min(m0 + 3, M - 1) * lda;
#ifdef HACC
    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#else
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#endif
    for (int k = 0; k < K; k += 8) {
        half8 x0 = vload8(0, a0 + k), x1 = vload8(0, a1 + k), x2 = vload8(0, a2 + k), x3 = vload8(0, a3 + k);
        half8 p0 = 0, p1 = 0, p2 = 0, p3 = 0, f;
#define HS(q) f = RH8(nx, k + q); p0 += x0.s##q * f; p1 += x1.s##q * f; p2 += x2.s##q * f; p3 += x3.s##q * f;
        HS(0) HS(1) HS(2) HS(3) HS(4) HS(5) HS(6) HS(7)
#ifdef HACC
        c0 += p0; c1 += p1; c2 += p2; c3 += p3;
#else
        c0 += convert_float8(p0); c1 += convert_float8(p1); c2 += convert_float8(p2); c3 += convert_float8(p3);
#endif
    }
    if (m0 < M) vstore8(convert_half8(c0), 0, Cm + m0 * ldc + nx * 8);
    if (m0 + 1 < M) vstore8(convert_half8(c1), 0, Cm + (m0 + 1) * ldc + nx * 8);
    if (m0 + 2 < M) vstore8(convert_half8(c2), 0, Cm + (m0 + 2) * ldc + nx * 8);
    if (m0 + 3 < M) vstore8(convert_half8(c3), 0, Cm + (m0 + 3) * ldc + nx * 8);
}
