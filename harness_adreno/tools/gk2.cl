// gk2.cl: gemm8 blocking / thread-allocation variants for tools/gbench.c (mode ik8: W as an RGBA-float image of 8
// halves per texel, texel (n/8, k)). Same arithmetic contract as kernels.cl gemm8: fp16 storage, fp32 products and sums.
//   TM    rows per work-item (4, 6, 8)        HA  1: keep A as half8 registers, convert each scalar at its use
//   RQX/RQY reqd_work_group_size              SGS qcom_reqd_sub_group_size("half" | "full")
//   BC    1: A rows through sub_group_broadcast (each fibre of a sub-group loads one 8-k slice, all lanes read it)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
#ifndef TM
#define TM 4
#endif
#ifndef HA
#define HA 0
#endif
#ifdef RQX
#define ATTR_RQ __attribute__((reqd_work_group_size(RQX, RQY, 1)))
#else
#define ATTR_RQ
#endif
#ifdef SGS
#define ATTR_SG __attribute__((qcom_reqd_sub_group_size(SGS)))
#else
#define ATTR_SG
#endif
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx, (y)))))
#if HA
#define AT half8
#define LDA(p) vload8(0, p)
#define XS(x, q) (float8)((float)(x).s##q)
#else
#define AT float8
#define LDA(p) convert_float8(vload8(0, p))
#define XS(x, q) (float8)((x).s##q)
#endif
#define R0(X, q) X(0, q)
#define R1(X, q) R0(X, q) X(1, q)
#define R2(X, q) R1(X, q) X(2, q)
#define R3(X, q) R2(X, q) X(3, q)
#define R4(X, q) R3(X, q) X(4, q)
#define R5(X, q) R4(X, q) X(5, q)
#define R6(X, q) R5(X, q) X(6, q)
#define R7(X, q) R6(X, q) X(7, q)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define TMM1_2 1
#define TMM1_4 3
#define TMM1_6 5
#define TMM1_8 7
#define RT_(n, X, q) R##n(X, q)
#define RT(n, X, q) RT_(n, X, q)
#define ROWS(X, q) RT(CAT(TMM1_, TM), X, q)
#ifndef AIMG
#define AIMG 0
#endif
#if AIMG == 2     /* A as an image2d of RGBA-float texels = 8 halves, texel (k / 8, m) (written by a copy kernel) */
#define AARG __read_only image2d_t A
#define DCL(i, q) float8 c##i = (float8)(0.0f); int a##i = min(m0 + i, M - 1);
#if HA
#define LD(i, q) AT x##i = as_half8(read_imagef(A, smp, (int2)(k >> 3, a##i)));
#else
#define LD(i, q) AT x##i = convert_float8(as_half8(read_imagef(A, smp, (int2)(k >> 3, a##i))));
#endif
#elif AIMG        /* A as an image1d_buffer of RGBA-float texels = 8 halves (texture path for A too) */
#define AARG __read_only image1d_buffer_t A
#define DCL(i, q) float8 c##i = (float8)(0.0f); int a##i = min(m0 + i, M - 1) * (lda >> 3);
#if HA
#define LD(i, q) AT x##i = as_half8(read_imagef(A, a##i + (k >> 3)));
#else
#define LD(i, q) AT x##i = convert_float8(as_half8(read_imagef(A, a##i + (k >> 3))));
#endif
#else
#define AARG __global const half *A
#define DCL(i, q) float8 c##i = (float8)(0.0f); __global const half *a##i = A + (long)min(m0 + i, M - 1) * lda;
#define LD(i, q) AT x##i = LDA(a##i + k);
#endif
#define MKR(i, q) c##i = mad(XS(x##i, q), f, c##i);
#define ST(i, q) if (m0 + i < M) vstore8(convert_half8(c##i + bv), 0, C + (long)(m0 + i) * ldc + n0);
#define MKQ(q) f = RB8(k + q); ROWS(MKR, q)
#define BODY \
    float8 f; \
    ROWS(DCL, 0) \
    for (int k = 0; k < K; k += 8) { \
        ROWS(LD, 0) \
        MKQ(0) MKQ(1) MKQ(2) MKQ(3) MKQ(4) MKQ(5) MKQ(6) MKQ(7) \
    } \
    float8 bv = vload8(0, bias + n0); \
    ROWS(ST, 0)
__kernel ATTR_RQ ATTR_SG void g8t(AARG, __read_only image2d_t B, __global half *C, __global const float *bias,
                                  int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * TM, n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    BODY
}

// g8u: rows uniform across the work-group (launch L = LX x 1): A loads are the same address in every fibre (broadcast);
// each fibre its own 8 columns. Same body as g8t.
__kernel ATTR_RQ ATTR_SG void g8u(AARG, __read_only image2d_t B, __global half *C, __global const float *bias,
                                  int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_group_id(1) * TM, n0 = nx * 8;
    if (n0 >= N) return;
    BODY
}

// g8h: as g8t, but each 8-k step runs as two 4-k halves in a non-unrolled loop (live texels 4 instead of 8: register
// footprint / occupancy probe). A stays half8 in registers; the half is selected per step.
#define DCLH(i, q) float8 c##i = (float8)(0.0f); __global const half *a##i = A + (long)min(m0 + i, M - 1) * lda;
#define LDH(i, q) half8 x##i = vload8(0, a##i + k);
#define SELH(i, q) half4 y##i = h ? x##i.hi : x##i.lo;
#define MKH(i, q) c##i = mad((float8)((float)y##i.s##q), f, c##i);
#define MKQH(q) f = RB8(k + 4 * h + q); ROWS(MKH, q)
__kernel ATTR_RQ ATTR_SG void g8h(__global const half *A, __read_only image2d_t B, __global half *C, __global const float *bias,
                                  int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * TM, n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    float8 f;
    ROWS(DCLH, 0)
    for (int k = 0; k < K; k += 8) {
        ROWS(LDH, 0)
        __attribute__((opencl_unroll_hint(1)))
        for (int h = 0; h < 2; h++) {
            ROWS(SELH, 0)
            MKQH(0) MKQH(1) MKQH(2) MKQH(3)
        }
    }
    float8 bv = vload8(0, bias + n0);
    ROWS(ST, 0)
}

// g8b: A through sub-group broadcasts. Launch L = LX x 1 (one sub-group covers LX column groups, all with the same TM
// rows). Each lane loads one 8-k slice (16 B, coalesced) of every row for a chunk of 8 * SG k values; the 8-k steps of
// the chunk then take the slice from lane j with sub_group_broadcast (4 x 32 bits per row). Each fibre: its own texels.
#define DCLB(i, q) float8 c##i = (float8)(0.0f); __global const uint4 *a##i = (__global const uint4 *)(A + (long)min(m0 + i, M - 1) * lda);
#define LDB(i, q) uint4 r##i = kc + 8 * ln < K ? a##i[(kc >> 3) + ln] : (uint4)(0);
#define BCB(i, q) float8 x##i = convert_float8(as_half8(sub_group_broadcast(r##i, (uint)j)));
#define MKB(i, q) c##i = mad((float8)(x##i.s##q), f, c##i);
#define MKQB(q) f = RB8(k + q); ROWS(MKB, q)
__kernel ATTR_RQ ATTR_SG void g8b(__global const half *A, __read_only image2d_t B, __global half *C, __global const float *bias,
                                  int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_group_id(1) * TM, n0 = nx * 8;
    int ln = (int)get_sub_group_local_id(), sg = (int)get_sub_group_size();
    float8 f;
    ROWS(DCLB, 0)
    for (int kc = 0; kc < K; kc += 8 * sg) {
        ROWS(LDB, 0)
        int nj = min(sg, (K - kc) >> 3);
        for (int j = 0; j < nj; j++) {
            int k = kc + 8 * j;
            ROWS(BCB, 0)
            MKQB(0) MKQB(1) MKQB(2) MKQB(3) MKQB(4) MKQB(5) MKQB(6) MKQB(7)
        }
    }
    if (n0 >= N) return;
    float8 bv = vload8(0, bias + n0);
    ROWS(ST, 0)
}

// g8p: g8t with explicit software pipelining: the raw texels (float4 = 8 halves) and A slices of step k + 8 are loaded
// before the arithmetic of step k (AIMG 0: A from the buffer as float4; 2: A from the image2d).
#if AIMG == 2
#define PA_ARG __read_only image2d_t A
#define PDCL(i, q) float8 c##i = (float8)(0.0f); int a##i = min(m0 + i, M - 1);
#define PLA(i, kk) read_imagef(A, smp, (int2)((kk) >> 3, a##i))
#else
#define PA_ARG __global const half *A
#define PDCL(i, q) float8 c##i = (float8)(0.0f); __global const float4 *a##i = (__global const float4 *)(A + (long)min(m0 + i, M - 1) * lda);
#define PLA(i, kk) a##i[(kk) >> 3]
#endif
#define PL0(i, q) float4 u##i = PLA(i, 0);
#define PLN(i, q) float4 v##i = PLA(i, kn);
#define PCV(i, q) float8 x##i = convert_float8(as_half8(u##i));
#define PSW(i, q) u##i = v##i;
#define PT(y) read_imagef(B, smp, (int2)(nx, (y)))
#define PMK(q) f = convert_float8(as_half8(t##q)); ROWS(MKR, q)
__kernel ATTR_RQ ATTR_SG void g8p(PA_ARG, __read_only image2d_t B, __global half *C, __global const float *bias,
                                  int M, int K, int N, int lda, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * TM, n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    float8 f;
    ROWS(PDCL, 0)
    ROWS(PL0, 0)
    float4 t0 = PT(0), t1 = PT(1), t2 = PT(2), t3 = PT(3), t4 = PT(4), t5 = PT(5), t6 = PT(6), t7 = PT(7);
    for (int k = 0; k < K; k += 8) {
        int kn = min(k + 8, K - 8);
        ROWS(PLN, 0)
        float4 s0 = PT(kn), s1 = PT(kn + 1), s2 = PT(kn + 2), s3 = PT(kn + 3), s4 = PT(kn + 4), s5 = PT(kn + 5),
               s6 = PT(kn + 6), s7 = PT(kn + 7);
        ROWS(PCV, 0)
        PMK(0) PMK(1) PMK(2) PMK(3) PMK(4) PMK(5) PMK(6) PMK(7)
        ROWS(PSW, 0)
        t0 = s0; t1 = s1; t2 = s2; t3 = s3; t4 = s4; t5 = s5; t6 = s6; t7 = s7;
    }
    float8 bv = vload8(0, bias + n0);
    ROWS(ST, 0)
}
