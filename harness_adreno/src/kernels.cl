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
#define CVT4(T) CAT(CVS4_, T)
#define CVT8(T) CAT(CVS8_, T)
#define CVS4_half rnh4
#define CVS8_half rnh8
#define CVS4_float convert_float4
#define CVS8_float convert_float8
#define CVS4_char convert_char4
#define CVS8_char convert_char8
#define CVS4_int convert_int4
#define CVS8_int convert_int8
#define CVS4_uchar convert_uchar4
#define CVS8_uchar convert_uchar8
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
/* Exact binary16 stores (pass 2). The A623's float -> half conversions (casts, convert_half*, convert_half*_rte) flush
 * results below 2^-14 (binary16 subnormals): 1.6 % of the int8 dequantisation outputs differed from the reference by
 * that (tools/dqtest.c); vstore_half* is exact but software-emulated (3.5x slower stores). rnh*: convert_half* for
 * |v| >= 2^-14, the subnormal mantissa by rint(|v| * 2^24) otherwise (exact RNE, ~6 ALU ops per element).
 * CVU0..2(x) / CVT4 / CVT8 use it whenever the output type is half (detected with CAT(U0, _IS_HALF)). */
#define half_IS_HALF 1
half rnh(float v)
{
    float a = fabs(v);
    ushort hb = as_ushort(convert_half(v)), sb = (ushort)((as_uint(v) >> 16) & 0x8000u) | (ushort)rint(a * 16777216.0f);
    ushort r = a < 6.103515625e-05f ? sb : hb;
    return as_half(r);
}
half4 rnh4(float4 v)
{
    float4 a = fabs(v);
    ushort4 hb = as_ushort4(convert_half4(v));
    ushort4 sb = convert_ushort4((as_uint4(v) >> 16) & 0x8000u) | convert_ushort4(rint(a * 16777216.0f));
    return as_half4(select(hb, sb, convert_short4(a < 6.103515625e-05f)));
}
half8 rnh8(float8 v) { return (half8)(rnh4(v.lo), rnh4(v.hi)); }
#if CAT(U0, _IS_HALF)
#define CVU0(x) rnh((float)(x))
#else
#define CVU0(x) ((U0)(x))
#endif
#if CAT(U1, _IS_HALF)
#define CVU1(x) rnh((float)(x))
#else
#define CVU1(x) ((U1)(x))
#endif
#if CAT(U2, _IS_HALF)
#define CVU2(x) rnh((float)(x))
#else
#define CVU2(x) ((U2)(x))
#endif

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

//@@ ew1
// unary maps (kern_ref.c ew1 / ews / kinds relu, sigmoid, gelu, gelu_exact, silu, tanh, softplus, mul_scalar)
float f1(float x, float p0, float p1)
{
#if OPC == 0
    return -x;
#elif OPC == 1
    return exp(x);
#elif OPC == 2
    return log(x);
#elif OPC == 3
    return sqrt(x);
#elif OPC == 4
    return 1.0f / sqrt(x);
#elif OPC == 5
    return fabs(x);
#elif OPC == 6
    return tanh(x);
#elif OPC == 7
    return 1.0f / (1.0f + exp(-x));
#elif OPC == 8
    return x > 0 ? x : 0.0f;
#elif OPC == 9
    return sin(x);
#elif OPC == 10
    return cos(x);
#elif OPC == 11
    return erf(x);
#elif OPC == 12
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f));
#elif OPC == 13
    return 0.5f * x * (1.0f + tanh(0.79788456080286536f * (x + 0.044715f * x * x * x)));
#elif OPC == 14
    return x / (1.0f + exp(-x));
#elif OPC == 15
    return x < p0 ? p0 : (x > p1 ? p1 : x);
#elif OPC == 16
    return 1.0f / x;
#elif OPC == 17
    return x * x;
#elif OPC == 19
    return x > 0 ? x : x * p0;
#elif OPC == 20
    return x > 0 ? x : p0 * (exp(x) - 1.0f);
#elif OPC == 30
    return x;
#elif OPC == 50
    return x > 20.0f ? x : log1p(exp(x));
#elif OPC == 100
    return x * p0;
#elif OPC == 200
    return x + p0;
#elif OPC == 201
    return x - p0;
#elif OPC == 202
    return p0 - x;
#elif OPC == 203
    return x * p0;
#elif OPC == 204
    return x / p0;
#elif OPC == 205
    return p0 / x;
#elif OPC == 206
    return pow(x, p0);
#elif OPC == 208
    return x < p0 ? p0 : x;
#elif OPC == 209
    return x > p0 ? p0 : x;
#else
#error "ew1: opcode"
#endif
}
__kernel void ew1(__global const T0 *x, __global U0 *y, int n, float p0, float p1)
{
    int i = (int)get_global_id(0) * 4;
    if (i + 4 <= n) {
        float4 v = convert_float4(vload4(0, x + i));
        v = (float4)(f1(v.s0, p0, p1), f1(v.s1, p0, p1), f1(v.s2, p0, p1), f1(v.s3, p0, p1));
        vstore4(CVT4(U0)(v), 0, y + i);
    } else
        for (; i < n; i++) y[i] = CVU0(f1(LDF(x, i), p0, p1));
}

//@@ ew2
// binary maps on equal shapes: add (0), mul (2), silu_mul (40)
float f2(float a, float b, float al)
{
#if OPC == 0
    return a + b;
#elif OPC == 2
    return a * b;
#elif OPC == 40
    return a / (1.0f + exp(-a)) * b;
#else
#error "ew2: opcode"
#endif
}
__kernel void ew2(__global const T0 *a, __global const T1 *b, __global U0 *y, int n)
{
    int i = (int)get_global_id(0) * 4;
    if (i + 4 <= n) {
        float4 u = convert_float4(vload4(0, a + i)), v = convert_float4(vload4(0, b + i));
        float4 r = (float4)(f2(u.s0, v.s0, 1), f2(u.s1, v.s1, 1), f2(u.s2, v.s2, 1), f2(u.s3, v.s3, 1));
        vstore4(CVT4(U0)(r), 0, y + i);
    } else
        for (; i < n; i++) y[i] = CVU0(f2(LDF(a, i), LDF(b, i), 1));
}

//@@ ew2s
// ewise2: 6-D broadcast / strided operands, contiguous output (kern_ref.c ew2)
float f2(float a, float b, float al)
{
#if OPC == 0
    return al == 1.0f ? a + b : a + al * b;
#elif OPC == 1
    return al == 1.0f ? a - b : a - al * b;
#elif OPC == 2
    return a * b;
#elif OPC == 3
    return a / b;
#elif OPC == 4
    return a > b ? a : b;
#elif OPC == 5
    return a < b ? a : b;
#elif OPC == 6
    return pow(a, b);
#else
#error "ew2s: opcode"
#endif
}
__kernel void ew2s(__global const T0 *a, __global const T1 *b, __global U0 *y, int d1, int d2, int d3, int d4, int d5,
                   int sa0, int sa1, int sa2, int sa3, int sa4, int sa5, int sb0, int sb1, int sb2, int sb3, int sb4, int sb5,
                   float al, int nouter)
{
    int i5 = (int)get_global_id(0), o = (int)get_global_id(1);
    if (i5 >= d5 || o >= nouter) return;
    int t = o;
    int i4 = t % d4; t /= d4;
    int i3 = t % d3; t /= d3;
    int i2 = t % d2; t /= d2;
    int i1 = t % d1; t /= d1;
    int i0 = t;
    int pa = i0 * sa0 + i1 * sa1 + i2 * sa2 + i3 * sa3 + i4 * sa4 + i5 * sa5;
    int pb = i0 * sb0 + i1 * sb1 + i2 * sb2 + i3 * sb3 + i4 * sb4 + i5 * sb5;
    y[o * d5 + i5] = CVU0(f2(LDF(a, pa), LDF(b, pb), al));
}

//@@ scopy
// strided_copy (6-D box gather, contiguous output) and the 2-D block copy of catn; ET = element storage type
__kernel void scopy(__global const ET *x, __global ET *y, int off, int d1, int d2, int d3, int d4, int d5,
                    int s0, int s1, int s2, int s3, int s4, int s5, int nouter)
{
    int i5 = (int)get_global_id(0), o = (int)get_global_id(1);
    if (i5 >= d5 || o >= nouter) return;
    int t = o;
    int i4 = t % d4; t /= d4;
    int i3 = t % d3; t /= d3;
    int i2 = t % d2; t /= d2;
    int i1 = t % d1; t /= d1;
    int i0 = t;
    y[o * d5 + i5] = x[off + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5];
}
// rows x len elements: y[r * dst_ld + dst_off + i] = x[r * src_ld + i]
__kernel void copy2d(__global const ET *x, __global ET *y, int len, int src_ld, int dst_ld, int dst_off, int rows)
{
    int i = (int)get_global_id(0), r = (int)get_global_id(1);
    if (i >= len || r >= rows) return;
    y[r * dst_ld + dst_off + i] = x[r * src_ld + i];
}

//@@ cast
__kernel void cast(__global const T0 *x, __global U0 *y, int n)
{
    int i = (int)get_global_id(0) * 4;
    if (i + 4 <= n) vstore4(CVT4(U0)(convert_float4(vload4(0, x + i))), 0, y + i);
    else for (; i < n; i++) y[i] = CVU0(LDF(x, i));
}

//@@ softmax
// one work-group per row (kern_ref.c K_SOFTMAX)
#ifndef SCALED
#define SCALED 0
#endif
/* SCALED: softmax(scale * x) (sdpa's scores); x and y may alias (each row is read before it is written: the
 * barriers in wg_sum separate the passes) */
__kernel void softmax(__global const T0 *x, __global U0 *y, int K
#if SCALED
                      , float scale
#endif
                      )
{
    __local float s[LWS];
    int m = (int)get_group_id(0), l = (int)get_local_id(0);
    __global const T0 *r = x + (long)m * K;
    __global U0 *o = y + (long)m * K;
    float mx = -INFINITY;
#if SCALED
#define SV(k) (LDF(r, k) * scale)
#else
#define SV(k) LDF(r, k)
#endif
    for (int k = l; k < K; k += LWS) mx = fmax(mx, SV(k));
    mx = wg_max(mx, s);
    float sum = 0.0f;
    for (int k = l; k < K; k += LWS) sum += exp(SV(k) - mx);
    sum = wg_sum(sum, s);
    for (int k = l; k < K; k += LWS) o[k] = CVU0((exp(SV(k) - mx) / sum));
}

//@@ lnorm
// layer_norm (HAS_G / HAS_B: affine weights, WT / BT types) and rms_norm (RMS); one work-group per row
__kernel void lnorm(__global const T0 *x, __global const WT *ga, __global const BT *be, __global U0 *y, int K, float eps)
{
    __local float s[LWS];
    int m = (int)get_group_id(0), l = (int)get_local_id(0);
    __global const T0 *r = x + (long)m * K;
    __global U0 *o = y + (long)m * K;
#if RMS
    float q = 0.0f;
    for (int k = l; k < K; k += LWS) { float v = LDF(r, k); q += v * v; }
    q = wg_sum(q, s);
    float d = sqrt(q / (float)K + eps);
    for (int k = l; k < K; k += LWS) o[k] = CVU0((LDF(r, k) / d));
#else
    float a = 0.0f;
    for (int k = l; k < K; k += LWS) a += LDF(r, k);
    float mean = wg_sum(a, s) / (float)K;
    float v = 0.0f;
    for (int k = l; k < K; k += LWS) { float t = LDF(r, k) - mean; v += t * t; }
    float rstd = 1.0f / sqrt(wg_sum(v, s) / (float)K + eps);
    for (int k = l; k < K; k += LWS) {
        float t = (LDF(r, k) - mean) * rstd;
#if HAS_G
        t = t * LDF(ga, k);
#endif
#if HAS_B
        t = t + LDF(be, k);
#endif
        o[k] = CVU0(t);
    }
#endif
}

//@@ rope
__kernel void rope(__global const T0 *x, __global const T1 *ct, __global const T2 *st, __global U0 *y, int H, int half_, int R)
{
    int j = (int)get_global_id(0), h = (int)get_global_id(1), r = (int)get_global_id(2);
    if (j >= half_ || h >= H || r >= R) return;
    long b = ((long)r * H + h) * 2 * half_;
    float c = LDF(ct, r * half_ + j), s = LDF(st, r * half_ + j);
    float x0 = LDF(x, b + j), x1 = LDF(x, b + half_ + j);
    y[b + j] = CVU0((x0 * c - x1 * s));
    y[b + half_ + j] = CVU0((x1 * c + x0 * s));
}

//@@ gemm
// C[M,N] = A[M,K] (lda) * B[K][ldb] + bias[N]: one work-item = 4 rows x 8 columns, fp32 accumulators, half4 reads of A,
// 8-wide reads of B (B padded to ldb, a multiple of 8). From ModelBlaster's fp16-math seed k_gemm
// (gpu_eval/harness/opencl/mb_opencl_kernels_f16_math.cpp). RELU fuses a following relu.
#define ROW(C, X) C = mad((float8)((float)X.s0), f0, C); C = mad((float8)((float)X.s1), f1, C); \
                  C = mad((float8)((float)X.s2), f2, C); C = mad((float8)((float)X.s3), f3, C);
#ifndef RELU
#define RELU 0
#endif
#define STR(R, Cr) if (m0 + R < M) { float8 v = Cr + bv; if (RELU) v = fmax(v, 0.0f); \
    __global U0 *yo = Cm + (long)(m0 + R) * ldc + n0; \
    if (n0 + 8 <= N) vstore8(CVT8(U0)(v), 0, yo); \
    else { float t[8]; vstore8(v, 0, t); for (int j = 0; j < N - n0; j++) yo[j] = CVU0(t[j]); } }
__kernel void gemm(__global const T0 *A, __global const WT *B, __global U0 *Cm, __global const float *bias,
                   int M, int K, int N, int lda, int ldb, int ldc)
{
    int n0 = (int)get_global_id(0) * 8, m0 = (int)get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0;
    __global const T0 *a0 = A + (long)m0 * lda;
    __global const T0 *a1 = A + (long)min(m0 + 1, M - 1) * lda;
    __global const T0 *a2 = A + (long)min(m0 + 2, M - 1) * lda;
    __global const T0 *a3 = A + (long)min(m0 + 3, M - 1) * lda;
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        __global const WT *bp = B + (long)k * ldb + n0;
        float8 f0 = convert_float8(vload8(0, bp)), f1 = convert_float8(vload8(0, bp + ldb));
        float8 f2 = convert_float8(vload8(0, bp + 2 * ldb)), f3 = convert_float8(vload8(0, bp + 3 * ldb));
        float4 x0 = convert_float4(vload4(0, a0 + k)), x1 = convert_float4(vload4(0, a1 + k));
        float4 x2 = convert_float4(vload4(0, a2 + k)), x3 = convert_float4(vload4(0, a3 + k));
        ROW(c0, x0) ROW(c1, x1) ROW(c2, x2) ROW(c3, x3)
    }
    for (; k < K; k++) {
        float8 f = convert_float8(vload8(0, B + (long)k * ldb + n0));
        c0 = mad((float8)(LDF(a0, k)), f, c0); c1 = mad((float8)(LDF(a1, k)), f, c1);
        c2 = mad((float8)(LDF(a2, k)), f, c2); c3 = mad((float8)(LDF(a3, k)), f, c3);
    }
    float8 bv = vload8(0, bias + n0);
    STR(0, c0) STR(1, c1) STR(2, c2) STR(3, c3)
}

//@@ bmm
// bmm_strided (kern_ref.c): C[x,y,m,n] = sum_k A[x,y,m,k] B[x,y,k,n], arbitrary element strides; one work-item =
// 4 x 4 outputs
__kernel void bmm(__global const T0 *a, __global const T1 *b, __global U0 *c, int B1, int M, int K, int N,
                  int ao, int as0, int as1, int asm_, int ask, int bo, int bs0, int bs1, int bsk, int bsn,
                  int co, int cs0, int cs1, int csm, int csn)
{
    int n0 = (int)get_global_id(0) * 4, m0 = (int)get_global_id(1) * 4, z = (int)get_global_id(2);
    if (n0 >= N || m0 >= M) return;
    int x = z / B1, yy = z % B1;
    __global const T0 *ab = a + ao + x * as0 + yy * as1;
    __global const T1 *bb = b + bo + x * bs0 + yy * bs1;
    int mi[4], ni[4];
    for (int i = 0; i < 4; i++) { mi[i] = min(m0 + i, M - 1) * asm_; ni[i] = min(n0 + i, N - 1) * bsn; }
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int k = 0; k < K; k++) {
        float av[4], bv[4];
        for (int i = 0; i < 4; i++) { av[i] = LDF(ab, mi[i] + k * ask); bv[i] = LDF(bb, k * bsk + ni[i]); }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = mad(av[i], bv[j], acc[i][j]);
    }
    __global U0 *cb = c + co + x * cs0 + yy * cs1;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            if (m0 + i < M && n0 + j < N) cb[(m0 + i) * csm + (n0 + j) * csn] = CVU0(acc[i][j]);
}
__kernel void fill0(__global U0 *c, int n)
{
    int i = (int)get_global_id(0);
    if (i < n) c[i] = CVU0(0);
}

//@@ conv
// conv2d NCHW, weights packed wt[IC*KH*KW][OCp] (OCp = OC up to a multiple of 8); one work-item = 4 consecutive output
// pixels of one row x 8 output channels; fp32 accumulators with the bias folded in. From ModelBlaster's fp16-math
// seed k_conv (mb_opencl_kernels_f16_math.cpp).
#ifndef RELU
#define RELU 0
#endif
#define LDX(J) (((J) >= 0 && (J) < IW) ? (float)xr[(J)] : 0.0f)
#define MAC(W, X0, X1, X2, X3) { float8 wf = convert_float8(W); \
    a0 = mad((float8)(X0), wf, a0); a1 = mad((float8)(X1), wf, a1); a2 = mad((float8)(X2), wf, a2); a3 = mad((float8)(X3), wf, a3); }
#define STC(J) if (oc0 + J < OC) { float4 o = (float4)(a0.s##J, a1.s##J, a2.s##J, a3.s##J); if (RELU) o = fmax(o, 0.0f); \
    __global U0 *yo = yb + J * pl; \
    if (nv >= 4) vstore4(CVT4(U0)(o), 0, yo); else { yo[0] = CVU0(o.s0); if (nv > 1) yo[1] = CVU0(o.s1); if (nv > 2) yo[2] = CVU0(o.s2); } }
__kernel void conv(__global const T0 *x, __global const WT *wt, __global const float *b, __global U0 *y,
                   int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW,
                   int SH, int SW, int PH, int PW, int DH, int DW, int OCp)
{
    int ow0 = (int)get_global_id(0) * 4, oh = (int)get_global_id(1), z = (int)get_global_id(2);
    if (ow0 >= OW || oh >= OH) return;
    int OCB = OCp / 8, ocb = z % OCB, n = z / OCB;
    int oc0 = ocb * 8;
    float8 bv = vload8(0, b + oc0);
    float8 a0 = bv, a1 = bv, a2 = bv, a3 = bv;
    __global const T0 *xn = x + (long)n * IC * IH * IW;
    for (int ic = 0; ic < IC; ic++) {
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh * DH;
            if (ih < 0 || ih >= IH) continue;
            __global const T0 *xr = xn + (long)(ic * IH + ih) * IW;
            __global const WT *wp = wt + (long)((ic * KH + kh) * KW) * OCp + oc0;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow0 * SW - PW + kw * DW;
                float x0 = LDX(iw), x1 = LDX(iw + SW), x2 = LDX(iw + 2 * SW), x3 = LDX(iw + 3 * SW);
                MAC(vload8(0, wp + kw * OCp), x0, x1, x2, x3)
            }
        }
    }
    long pl = (long)OH * OW;
    __global U0 *yb = y + ((long)n * OC + oc0) * pl + (long)oh * OW + ow0;
    int nv = OW - ow0;
    STC(0) STC(1) STC(2) STC(3) STC(4) STC(5) STC(6) STC(7)
}

//@@ convt
// conv_transpose2d (weight [IC, OC/G, KH, KW]), gather form: one output per work-item
__kernel void convt(__global const T0 *x, __global const WT *w, __global const float *b, __global U0 *y,
                    int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW, int SH, int SW, int PH, int PW,
                    int DH, int DW, int G, int N)
{
    int ow = (int)get_global_id(0), oh = (int)get_global_id(1), z = (int)get_global_id(2);
    if (ow >= OW || oh >= OH || z >= N * OC) return;
    int oc = z % OC, n = z / OC;
    int icg = IC / G, ocg = OC / G, g = oc / ocg, o = oc % ocg;
    float acc = b[oc];
    for (int kh = 0; kh < KH; kh++) {
        int th = oh + PH - kh * DH;
        if (th < 0 || th % SH) continue;
        int ih = th / SH;
        if (ih >= IH) continue;
        for (int kw = 0; kw < KW; kw++) {
            int tw = ow + PW - kw * DW;
            if (tw < 0 || tw % SW) continue;
            int iw = tw / SW;
            if (iw >= IW) continue;
            for (int c = 0; c < icg; c++) {
                int ic = g * icg + c;
                acc = mad(LDF(x, ((n * IC + ic) * IH + ih) * IW + iw), LDF(w, ((ic * ocg + o) * KH + kh) * KW + kw), acc);
            }
        }
    }
    y[((n * OC + oc) * OH + oh) * OW + ow] = CVU0(acc);
}

//@@ maxpool
__kernel void maxpool(__global const T0 *x, __global U0 *y, int NC, int IH, int IW, int OH, int OW, int KH, int KW,
                      int SH, int SW, int PH, int PW, int DH, int DW, int nhwc)
{
    int ow = (int)get_global_id(0), oh = (int)get_global_id(1), c = (int)get_global_id(2);
    if (ow >= OW || oh >= OH || c >= NC) return;
    float m = -INFINITY;
    for (int kh = 0; kh < KH; kh++) {
        int ih = oh * SH - PH + kh * DH;
        if (ih < 0 || ih >= IH) continue;
        for (int kw = 0; kw < KW; kw++) {
            int iw = ow * SW - PW + kw * DW;
            if (iw < 0 || iw >= IW) continue;
            float v = nhwc ? LDF(x, (ih * IW + iw) * NC + c) : LDF(x, (c * IH + ih) * IW + iw);
            m = fmax(m, v);
        }
    }
    if (nhwc) y[(oh * OW + ow) * NC + c] = CVU0(m);
    else y[(c * OH + oh) * OW + ow] = CVU0(m);
}

//@@ im2col
// [IC, IH, IW] -> [OH*OW, IC*KH*KW]; nhwc: [IH*IW, IC] -> [OH*OW, KH*KW*IC]
__kernel void im2col(__global const T0 *x, __global U0 *y, int IC, int IH, int IW, int OW, int KH, int KW, int SH, int SW,
                     int PH, int PW, int DH, int DW, int nhwc, int rows)
{
    int kk = (int)get_global_id(0), r = (int)get_global_id(1);
    int KK = IC * KH * KW;
    if (kk >= KK || r >= rows) return;
    int oh = r / OW, ow = r % OW, ic, kh, kw;
    if (nhwc) { ic = kk % IC; int t = kk / IC; kw = t % KW; kh = t / KW; }
    else { kw = kk % KW; int t = kk / KW; kh = t % KH; ic = t / KH; }
    int ih = oh * SH - PH + kh * DH, iw = ow * SW - PW + kw * DW;
    float v = 0.0f;
    if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) v = nhwc ? LDF(x, (ih * IW + iw) * IC + ic) : LDF(x, (ic * IH + ih) * IW + iw);
    y[(long)r * KK + kk] = CVU0(v);
}

//@@ sdpa
// softmax(q k^T / sqrt(D)) v, one work-group per (head, query row); scores in local memory (S <= SMAX)
__kernel void sdpa(__global const T0 *q, __global const T1 *k, __global const T2 *v, __global U0 *y, int S, int D, float scale)
{
    __local float sc[SMAX];
    __local float red[LWS];
    int i = (int)get_group_id(0), b = (int)get_group_id(1), l = (int)get_local_id(0);
    __global const T0 *qi = q + ((long)b * S + i) * D;
    __global const T1 *kb = k + (long)b * S * D;
    __global const T2 *vb = v + (long)b * S * D;
    float mx = -INFINITY;
    for (int j = l; j < S; j += LWS) {
        float a = 0.0f;
        for (int d = 0; d < D; d++) a = mad(LDF(qi, d), LDF(kb, j * D + d), a);
        a *= scale;
        sc[j] = a;
        mx = fmax(mx, a);
    }
    mx = wg_max(mx, red);
    float sum = 0.0f;
    for (int j = l; j < S; j += LWS) { float e = exp(sc[j] - mx); sc[j] = e; sum += e; }
    sum = wg_sum(sum, red);
    for (int d = l; d < D; d += LWS) {
        float a = 0.0f;
        for (int j = 0; j < S; j++) a = mad(sc[j], LDF(vb, j * D + d), a);
        y[((long)b * S + i) * D + d] = CVU0((a / sum));
    }
}

//@@ quant
// quantize_rows_s8 (kern_ref.c, bit-exact): one work-group per row; built with FP_CONTRACT off and correctly rounded
// division (-cl-fp32-correctly-rounded-divide-sqrt)
#pragma OPENCL FP_CONTRACT OFF
/* correctly rounded a / b without -cl-fp32-correctly-rounded-divide-sqrt (not accepted by this compiler, -43): the
 * candidate and its two neighbours, exact residuals by fma, the smallest |residual| wins (ties: even mantissa) */
float cr_div(float a, float b)
{
    float q = a / b, best = q, rb = fabs(fma(-q, b, a));
    float c1 = nextafter(q, INFINITY), c2 = nextafter(q, -INFINITY);
    float r1 = fabs(fma(-c1, b, a)), r2 = fabs(fma(-c2, b, a));
    if (r1 < rb || (r1 == rb && !(as_uint(c1) & 1))) { best = c1; rb = r1; }
    if (r2 < rb || (r2 == rb && !(as_uint(c2) & 1))) { best = c2; rb = r2; }
    return best;
}
__kernel void quant(__global const T0 *x, __global const float *ci, __global char *o, __global float *rs, int K)
{
    __local float s[LWS];
    int m = (int)get_group_id(0), l = (int)get_local_id(0);
    __global const T0 *r = x + (long)m * K;
    float amax = 0.0f;
    for (int k = l; k < K; k += LWS) amax = fmax(amax, fabs(LDF(r, k) * ci[k]));
    amax = wg_max(amax, s);
    const float sc = amax > 0.0f ? cr_div(amax, 127.0f) : 1.0f;
    const float inv = cr_div(1.0f, sc);
    if (l == 0) rs[m] = sc;
    __global char *oo = o + (long)m * K;
    for (int k = l; k < K; k += LWS) {
        float v = LDF(r, k) * ci[k];
        float qv = round(v * inv);
        if (!(qv >= -127.0f)) qv = -127.0f;
        if (qv > 127.0f) qv = 127.0f;
        oo[k] = (char)(int)qv;
    }
}

//@@ lins8
// int8 GEMM (linear_dq_s8 / linear3_dq_s8 / linear_dq_add_s8) on the cl_qcom_dot_product8 builtin. qcom_dot8_acc(a, b, c)
// = c + sum_j s8(a_j) * u8(b_j) (ubench/qdot_check.c), so weights are stored as u8 (w + 128) packed wq[K4][Np] (4 k per
// uint) and the product is corrected by 128 * rowsum(a) (rowsum by the same builtin on 0x01010101). Exact int32
// accumulation; the dequantisation y = (float)((double)acc * ((double)rs * (double)ws)) emulated in fp32 with
// error-free products (kern_ref.c computes it in double). One work-item = 4 rows x 8 columns.
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#pragma OPENCL FP_CONTRACT OFF
#ifndef NOUT3
#define NOUT3 0
#endif
#ifndef ADD
#define ADD 0
#endif
float dq(int acc, float rs, float ws)
{
    float sh = rs * ws, sl = fma(rs, ws, -sh);                 /* rs * ws = sh + sl exactly */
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
#define DOTROW(R, AW) { acc##R##0 = qcom_dot8_acc(AW, bw.s0, acc##R##0); acc##R##1 = qcom_dot8_acc(AW, bw.s1, acc##R##1); \
    acc##R##2 = qcom_dot8_acc(AW, bw.s2, acc##R##2); acc##R##3 = qcom_dot8_acc(AW, bw.s3, acc##R##3); \
    acc##R##4 = qcom_dot8_acc(AW, bw.s4, acc##R##4); acc##R##5 = qcom_dot8_acc(AW, bw.s5, acc##R##5); \
    acc##R##6 = qcom_dot8_acc(AW, bw.s6, acc##R##6); acc##R##7 = qcom_dot8_acc(AW, bw.s7, acc##R##7); \
    rsum##R = qcom_dot8_acc(AW, 0x01010101u, rsum##R); }
__constant sampler_t smpq = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
__kernel void lins8(__global const char *A, __global const float *rsc, __read_only image2d_t Bimg, __global const char *Wt,
                    __global const float *bias, __global const float *wsc, __global const T2 *addend,
                    __global U0 *y0, __global U1 *y1, __global U2 *y2, int M, int K, int N, int Np, int N0, int N1
#if ACCOUT
                    , __global int *accbuf
#endif
                    )
{
    int n0 = (int)get_global_id(0) * 8, m0 = (int)get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    int acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0, acc04 = 0, acc05 = 0, acc06 = 0, acc07 = 0;
    int acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0, acc14 = 0, acc15 = 0, acc16 = 0, acc17 = 0;
    int acc20 = 0, acc21 = 0, acc22 = 0, acc23 = 0, acc24 = 0, acc25 = 0, acc26 = 0, acc27 = 0;
    int acc30 = 0, acc31 = 0, acc32 = 0, acc33 = 0, acc34 = 0, acc35 = 0, acc36 = 0, acc37 = 0;
    int rsum0 = 0, rsum1 = 0, rsum2 = 0, rsum3 = 0;
    __global const char *a0 = A + (long)m0 * K;
    __global const char *a1 = A + (long)min(m0 + 1, M - 1) * K;
    __global const char *a2 = A + (long)min(m0 + 2, M - 1) * K;
    __global const char *a3 = A + (long)min(m0 + 3, M - 1) * K;
    int K4 = K >> 2, K16 = K >> 4, nq = n0 >> 2;
    /* 16 k per step: one 16-byte load per A row, two RGBA-uint32 texels (8 columns) of Bimg per 4 k
     * (tools: 901_int8_gemm_dot8 variants, 74 -> 155 GOP/s on CLIPSeg fc1) */
    for (int kq = 0; kq < K16; kq++) {
        uint4 q0 = as_uint4(vload16(kq, a0)), q1 = as_uint4(vload16(kq, a1)), q2 = as_uint4(vload16(kq, a2)), q3 = as_uint4(vload16(kq, a3));
        uint8 bw;
#define QSTEP(c) bw = (uint8)(read_imageui(Bimg, smpq, (int2)(nq, kq * 4 + c)), read_imageui(Bimg, smpq, (int2)(nq + 1, kq * 4 + c))); \
        DOTROW(0, q0.s##c) DOTROW(1, q1.s##c) DOTROW(2, q2.s##c) DOTROW(3, q3.s##c)
        QSTEP(0) QSTEP(1) QSTEP(2) QSTEP(3)
    }
    for (int kw = K16 * 4; kw < K4; kw++) {
        uint8 bw = (uint8)(read_imageui(Bimg, smpq, (int2)(nq, kw)), read_imageui(Bimg, smpq, (int2)(nq + 1, kw)));
        uint w0 = as_uint(vload4(kw, a0)), w1 = as_uint(vload4(kw, a1)), w2 = as_uint(vload4(kw, a2)), w3 = as_uint(vload4(kw, a3));
        DOTROW(0, w0) DOTROW(1, w1) DOTROW(2, w2) DOTROW(3, w3)
    }
    /* K % 4 tail: plain int8 products (named accumulators: a private int acc[4][8] array spills) */
    for (int k = K4 * 4; k < K; k++) {
        int x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
#define TAILJ(j) { int wv = Wt[(long)min(n0 + j, N - 1) * K + k]; acc0##j += x0 * wv; acc1##j += x1 * wv; acc2##j += x2 * wv; acc3##j += x3 * wv; }
        TAILJ(0) TAILJ(1) TAILJ(2) TAILJ(3) TAILJ(4) TAILJ(5) TAILJ(6) TAILJ(7)
    }
#if HAS_BIAS
#define BADD(v, n) v = v + bias[n];
#else
#define BADD(v, n)
#endif
#if ADD
#define AADD(v, m, n) v = LDF(addend, (long)(m) * N + (n)) + v;
#else
#define AADD(v, m, n)
#endif
#if NOUT3
#define OSTORE(m, n, v) if ((n) < N0) y0[(long)(m) * N0 + (n)] = CVU0((v)); \
        else if ((n) < N0 + N1) y1[(long)(m) * N1 + ((n) - N0)] = CVU1((v)); \
        else y2[(long)(m) * (N - N0 - N1) + ((n) - N0 - N1)] = CVU2((v));
#else
#define OSTORE(m, n, v) y0[(long)(m) * N + (n)] = CVU0((v));
#endif
#define EPI(R, j) if (n0 + j < N) { int n = n0 + j; float v = dq(acc##R##j - 128 * rsum##R, r, wsc[n]); BADD(v, n) AADD(v, m0 + R, n) OSTORE(m0 + R, n, v) }
#define EPIROW(R) if (m0 + R < M) { float r = rsc[m0 + R]; EPI(R, 0) EPI(R, 1) EPI(R, 2) EPI(R, 3) EPI(R, 4) EPI(R, 5) EPI(R, 6) EPI(R, 7) }
#if ACCOUT
    /* split epilogue: the exact int32 sums go to a scratch [M][Np]; dqepi applies the dequantisation (an inline
     * epilogue made the whole kernel 2-8x slower in the models: register pressure of dq + three outputs) */
#define AROW(R) if (m0 + R < M) vstore8((int8)(acc##R##0, acc##R##1, acc##R##2, acc##R##3, acc##R##4, acc##R##5, acc##R##6, acc##R##7) \
        - (int8)(128 * rsum##R), 0, accbuf + (long)(m0 + R) * Np + n0);
    AROW(0) AROW(1) AROW(2) AROW(3)
#else
    EPIROW(0) EPIROW(1) EPIROW(2) EPIROW(3)
#endif
}
/* the dequantisation epilogue of lins8 (ACCOUT), one output element per work-item */
__kernel void dqepi(__global const int *accbuf, __global const float *rsc, __global const float *bias, __global const float *wsc,
                    __global const T2 *addend, __global U0 *y0, __global U1 *y1, __global U2 *y2, int M, int N, int Np, int N0, int N1)
{
    int n = (int)get_global_id(0), m = (int)get_global_id(1);
    if (n >= N || m >= M) return;
    float v = dq(accbuf[(long)m * Np + n], rsc[m], wsc[n]);
    BADD(v, n) AADD(v, m, n) OSTORE(m, n, v)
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
#if ROWBIAS
#define BV(R) ((float8)(bias[m0 + R]))
#else
#define BV(R) bv
#endif
#define ST8(R, Cr) if (m0 + R < M) { float8 v = Cr + BV(R); if (RELU) v = fmax(v, 0.0f); \
    __global U0 *yo = C + (long)(m0 + R) * ldc + n0; \
    if (n0 + 8 <= N) vstore8(CVT8(U0)(v), 0, yo); \
    else { TL(0) TL(1) TL(2) TL(3) TL(4) TL(5) TL(6) } }
/* tail columns without a private array (a private float t[8] here cost 1.7x on the whole kernel: register spill) */
#define TL(j) if (n0 + j < N) yo[j] = CVU0(v.s##j);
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
#if ROWBIAS
    float8 bv = 0;
#else
    float8 bv = vload8(0, bias + n0);
#endif
    ST8(0, c0) ST8(1, c1) ST8(2, c2) ST8(3, c3)
}

/* split-K for few-row GEMMs (pass 2): with M <= 64 the plain launch has 128-512 fibres, too few to cover the load
 * latency (gemm8 at K = 256: 0.24 ms for M = 16, 32 and 64 alike). Slice z of KS k values writes fp32 partials
 * P[z][M][Np]; skred adds the slices in z order (fp32), adds the bias and rounds once. */
__kernel void gemm8sk(__global const T0 *A, __read_only image2d_t B, __global float *Pp, int M, int K, int N, int lda,
                      int Np, int KS)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * 4, n0 = nx * 8, z = (int)get_global_id(2);
    if (n0 >= N || m0 >= M) return;
    int kb = z * KS, ke = min(K, kb + KS);
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    __global const T0 *a0 = A + (long)m0 * lda;
    __global const T0 *a1 = A + (long)min(m0 + 1, M - 1) * lda;
    __global const T0 *a2 = A + (long)min(m0 + 2, M - 1) * lda;
    __global const T0 *a3 = A + (long)min(m0 + 3, M - 1) * lda;
    for (int k = kb; k < ke; k += 8) {
        float8 x0 = convert_float8(vload8(0, a0 + k)), x1 = convert_float8(vload8(0, a1 + k));
        float8 x2 = convert_float8(vload8(0, a2 + k)), x3 = convert_float8(vload8(0, a3 + k));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    __global float *pz = Pp + ((long)z * M + m0) * Np + n0;
    vstore8(c0, 0, pz);
    if (m0 + 1 < M) vstore8(c1, 0, pz + Np);
    if (m0 + 2 < M) vstore8(c2, 0, pz + 2 * Np);
    if (m0 + 3 < M) vstore8(c3, 0, pz + 3 * Np);
}
__kernel void skred(__global const float *Pp, __global U0 *C, __global const float *bias, int M, int N, int Np, int S, int ldc)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1), n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    float8 v = vload8(0, Pp + (long)m0 * Np + n0);
    for (int z = 1; z < S; z++) v += vload8(0, Pp + ((long)z * M + m0) * Np + n0);
    v += vload8(0, bias + n0);
    __global U0 *yo = C + (long)m0 * ldc + n0;
    if (n0 + 8 <= N) vstore8(CVT8(U0)(v), 0, yo);
    else { TL(0) TL(1) TL(2) TL(3) TL(4) TL(5) TL(6) }
}

//@@ gemv
// few-row GEMM (M <= 4): one work-group of LWS work-items per 8 columns, each summing a strided K slice of
// Bp[n/8][K][8] (half, streamed once: the op is bandwidth-bound), then a tree reduction in local memory
__kernel void gemv(__global const T0 *A, __global const half *Bp, __global U0 *C, __global const float *bias,
                   int M, int K, int N, int lda, int ldc)
{
    __local float8 red[LWS];
    int nb = (int)get_group_id(0), l = (int)get_local_id(0), n0 = nb * 8;
    float8 acc[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
    __global const half *bp = Bp + (long)nb * K * 8;
    for (int k = l; k < K; k += LWS) {
        float8 w = convert_float8(vload8(k, bp));
        for (int m = 0; m < M; m++) acc[m] = mad((float8)(LDF(A, (long)m * lda + k)), w, acc[m]);
    }
    for (int m = 0; m < M; m++) {
        red[l] = acc[m];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = LWS / 2; o > 0; o >>= 1) {
            if (l < o) red[l] += red[l + o];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (l == 0) {
            float8 v = red[0] + vload8(0, bias + n0);
#if RELU
            v = fmax(v, 0.0f);
#endif
            float t[8];
            vstore8(v, 0, t);
            for (int j = 0; j < 8 && n0 + j < N; j++) C[(long)m * ldc + n0 + j] = CVU0(t[j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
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
        else { yo[0] = CVU0(ov.s0); if (p0 + 1 < P) yo[1] = CVU0(ov.s1); if (p0 + 2 < P) yo[2] = CVU0(ov.s2); } }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}
//@@ bmm2
// bmm_strided with k-contiguous A (ask == 1). NT (B k-contiguous, bsk == 1: q k^T): one work-item = 4 x 4 outputs,
// 8 k per step, scalar accumulators fed by dot products. NN (B n-contiguous, bsn == 1: p v): 4 x 8 outputs, B rows
// read 8-wide. Everything in named registers (arrays of vectors were spilled to private memory by the compiler).
// Requires K % 8 == 0 (checked on the host).
#ifndef NT
#define NT 1
#endif
#define LA(i) __global const T0 *ar##i = ab + min(m0 + i, M - 1) * asm_;
__kernel void bmm2(__global const T0 *a, __global const T1 *b, __global U0 *c, int B1, int M, int K, int N,
                   int ao, int as0, int as1, int asm_, int bo, int bs0, int bs1, int bsk, int bsn,
                   int co, int cs0, int cs1, int csm, int csn)
{
    int z = (int)get_global_id(2), x = z / B1, yy = z - x * B1;
    __global const T0 *ab = a + ao + x * as0 + yy * as1;
    __global const T1 *bb = b + bo + x * bs0 + yy * bs1;
    __global U0 *cb = c + co + x * cs0 + yy * cs1;
#if NT
    int n0 = (int)get_global_id(0) * 4, m0 = (int)get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    LA(0) LA(1) LA(2) LA(3)
    __global const T1 *b0 = bb + min(n0, N - 1) * bsn, *b1 = bb + min(n0 + 1, N - 1) * bsn;
    __global const T1 *b2 = bb + min(n0 + 2, N - 1) * bsn, *b3 = bb + min(n0 + 3, N - 1) * bsn;
    float4 r0 = 0, r1 = 0, r2 = 0, r3 = 0;               /* r_i = (C[i][0..3]) */
    for (int k = 0; k < K; k += 8) {
        float8 x0 = convert_float8(vload8(0, ar0 + k)), x1 = convert_float8(vload8(0, ar1 + k));
        float8 x2 = convert_float8(vload8(0, ar2 + k)), x3 = convert_float8(vload8(0, ar3 + k));
        float8 w;
#define DJ(J, S) w = convert_float8(vload8(0, b##J + k)); \
        r0.S += dot(x0.lo, w.lo) + dot(x0.hi, w.hi); r1.S += dot(x1.lo, w.lo) + dot(x1.hi, w.hi); \
        r2.S += dot(x2.lo, w.lo) + dot(x2.hi, w.hi); r3.S += dot(x3.lo, w.lo) + dot(x3.hi, w.hi);
        DJ(0, s0) DJ(1, s1) DJ(2, s2) DJ(3, s3)
    }
#define STN(i) if (m0 + i < M) { __global U0 *cr = cb + (m0 + i) * csm + n0 * csn; \
        if (csn == 1 && n0 + 4 <= N) vstore4(CVT4(U0)(r##i), 0, cr); \
        else { cr[0] = CVU0(r##i.s0); if (n0 + 1 < N) cr[csn] = CVU0(r##i.s1); if (n0 + 2 < N) cr[2 * csn] = CVU0(r##i.s2); \
               if (n0 + 3 < N) cr[3 * csn] = CVU0(r##i.s3); } }
    STN(0) STN(1) STN(2) STN(3)
#else
    int n0 = (int)get_global_id(0) * 8, m0 = (int)get_global_id(1) * 4;
    if (n0 >= N || m0 >= M) return;
    LA(0) LA(1) LA(2) LA(3)
    float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0, w;
    const int nn = min(n0, N - 8);                           /* N >= 8 (host): read a full row slice, mask on store */
    const int K8 = K & ~7;
    int k = 0;
    for (; k < K8; k += 8) {
        float8 x0 = convert_float8(vload8(0, ar0 + k)), x1 = convert_float8(vload8(0, ar1 + k));
        float8 x2 = convert_float8(vload8(0, ar2 + k)), x3 = convert_float8(vload8(0, ar3 + k));
#define NQ(q) w = convert_float8(vload8(0, bb + (k + q) * bsk + nn)); \
        c0 = mad((float8)(x0.s##q), w, c0); c1 = mad((float8)(x1.s##q), w, c1); c2 = mad((float8)(x2.s##q), w, c2); c3 = mad((float8)(x3.s##q), w, c3);
        NQ(0) NQ(1) NQ(2) NQ(3) NQ(4) NQ(5) NQ(6) NQ(7)
    }
    for (; k < K; k++) {
        w = convert_float8(vload8(0, bb + k * bsk + nn));
        c0 = mad((float8)(LDF(ar0, k)), w, c0); c1 = mad((float8)(LDF(ar1, k)), w, c1);
        c2 = mad((float8)(LDF(ar2, k)), w, c2); c3 = mad((float8)(LDF(ar3, k)), w, c3);
    }
    const int sh = n0 - nn;                                  /* columns [n0, N) are c[sh..] of this slice */
#define SJ(i, j) if (j >= sh) cr[(nn + j) * csn] = CVU0(c##i.s##j);
#define STM(i) if (m0 + i < M) { __global U0 *cr = cb + (m0 + i) * csm; \
        if (!sh && csn == 1) vstore8(CVT8(U0)(c##i), 0, cr + n0); \
        else { SJ(i, 0) SJ(i, 1) SJ(i, 2) SJ(i, 3) SJ(i, 4) SJ(i, 5) SJ(i, 6) SJ(i, 7) } }
    STM(0) STM(1) STM(2) STM(3)
#endif
}
//@@ im2img
// conv2d input -> im2col image for gemm8 with the roles swapped (C[OC][P] = W[OC][K] x X[K][P]): texel (p/8, k) holds the
// 8 pixels p..p+7 of row k = (ic * KH + kh) * KW + kw (the weights' own order); rows k >= K and pixels >= P are zero.
// With KFOLD: k -> texel (p/8 + (k >> 14) * NXW, k & 16383) (images are at most 16384 high).
__kernel void im2img(__global const T0 *x, __write_only image2d_t img, int IC, int IH, int IW, int OW, int KH, int KW,
                     int SH, int SW, int PH, int PW, int DH, int DW, int P, int K, int Kp)
{
    int pb = (int)get_global_id(0), k = (int)get_global_id(1);
    if (k >= Kp || pb * 8 >= P + 7) return;
    int kw = k % KW, t = k / KW, kh = t % KH, ic = t / KH;
#define PX(j) { int p = pb * 8 + j; float r = 0.0f; \
        if (k < K && p < P) { int oh = p / OW, ow = p - oh * OW, ih = oh * SH - PH + kh * DH, iw = ow * SW - PW + kw * DW; \
            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) r = (float)x[((long)ic * IH + ih) * IW + iw]; } v##j = r; }
    float v0, v1, v2, v3, v4, v5, v6, v7;
    PX(0) PX(1) PX(2) PX(3) PX(4) PX(5) PX(6) PX(7)
    half8 h = convert_half8((float8)(v0, v1, v2, v3, v4, v5, v6, v7));
#ifdef NXW
    write_imagef(img, (int2)(pb + (k >> 14) * NXW, k & 16383), as_float4(h));
#else
    write_imagef(img, (int2)(pb, k), as_float4(h));
#endif
}
//@@ convg
// conv2d as im2col + the gemm8 body (pass 2). convh (implicit GEMM) needs 544-592 B of registers per fibre against
// gemm8's 512 B; above 512 B only 2 instead of 3 waves of 64 fit the 96 KB register file and the same arithmetic runs
// at 70-83 instead of 134-139 GFLOP/s (tools/cbench.c). Here im2col8 copies the zero-bordered NHWC input to a
// [P][KK] half scratch (8 channels per work-item, a pure copy), and convg runs gemm8's loop (512 B) on it with the
// conv's NCHW epilogue. Same arithmetic order as convh (k = (kh * KW + kw) * IC + ic, fp32 sums of exact products).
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
/* padded NHWC x [IH + 2 PH][IW + 2 PW][IC] -> col [P][KK] (KK = KH * KW * IC, IC % 8 == 0); work-item = 8 channels */
__kernel void im2col8(__global const half *x, __global half *col, int IC, int IW, int OW, int KW, int SH, int SW,
                      int PW, int DH, int DW, int P, int KK)
{
    int kb = (int)get_global_id(0) * 8, p = (int)get_global_id(1);
    if (kb >= KK || p >= P) return;
    int IWp = IW + 2 * PW, tap = kb / IC, ic = kb - tap * IC, kh = tap / KW, kw = tap - kh * KW;
    int oh = p / OW, ow = p - oh * OW;
    vstore8(vload8(0, x + ((long)(oh * SH + kh * DH) * IWp + ow * SW + kw * DW) * IC + ic), 0, col + (long)p * KK + kb);
}
__kernel void convg(__global const half *A, __read_only image2d_t B, __global const float *bias, __global U0 *y,
                    int M, int K, int N)
{
    /* = gemm8 with A = col [M = P][K = KK], N = OC; output NCHW y[n][p] */
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    if (n0 >= N || m0 >= M) return;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    __global const half *a0 = A + (long)m0 * K;
    __global const half *a1 = A + (long)min(m0 + 1, M - 1) * K;
    __global const half *a2 = A + (long)min(m0 + 2, M - 1) * K;
    __global const half *a3 = A + (long)min(m0 + 3, M - 1) * K;
    for (int k = 0; k < K; k += 8) {
        float8 x0 = convert_float8(vload8(0, a0 + k)), x1 = convert_float8(vload8(0, a1 + k));
        float8 x2 = convert_float8(vload8(0, a2 + k)), x3 = convert_float8(vload8(0, a3 + k));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    float8 bv = vload8(0, bias + n0);
    c0 += bv; c1 += bv; c2 += bv; c3 += bv;
    if (RELU) { c0 = fmax(c0, 0.0f); c1 = fmax(c1, 0.0f); c2 = fmax(c2, 0.0f); c3 = fmax(c3, 0.0f); }
#define OCJ(j) if (n0 + j < N) { __global U0 *yo = y + (long)(n0 + j) * M + m0; \
        float4 ov = (float4)(c0.s##j, c1.s##j, c2.s##j, c3.s##j); \
        if (m0 + 4 <= M) vstore4(CVT4(U0)(ov), 0, yo); \
        else { yo[0] = CVU0(ov.s0); if (m0 + 1 < M) yo[1] = CVU0(ov.s1); if (m0 + 2 < M) yo[2] = CVU0(ov.s2); } }
    OCJ(0) OCJ(1) OCJ(2) OCJ(3) OCJ(4) OCJ(5) OCJ(6) OCJ(7)
}
//@@ bmmi
// batched matmul through the texture path (pass 2): bpack copies the B operand of every batch into an RGBA-float
// image of 8 halves per texel, texel (n/8, z * Kp + k) (rows k >= K and columns n >= N zero), then bg8 runs the gemm8
// loop per batch (fp32 products and sums of the fp16 / fp32 operands, as bmm2). B must be binary16 (T1 = half).
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
__kernel void bpack(__global const T1 *b, __write_only image2d_t img, int B1, int K, int N, int Kp,
                    int bo, int bs0, int bs1, int bsk, int bsn)
{
    int nb = (int)get_global_id(0), k = (int)get_global_id(1), z = (int)get_global_id(2), x = z / B1, yy = z - x * B1;
    if (k >= Kp || nb * 8 >= N + 7) return;
    __global const T1 *bb = b + bo + x * bs0 + yy * bs1 + (long)k * bsk;
    half8 h = (half8)(0.0h);
    if (k < K) {
        int n0 = nb * 8;
        if (bsn == 1 && n0 + 8 <= N) h = vload8(0, (__global const half *)(bb + n0));
        else {
            half t0 = n0 < N ? bb[n0 * bsn] : 0.0h, t1 = n0 + 1 < N ? bb[(n0 + 1) * bsn] : 0.0h;
            half t2 = n0 + 2 < N ? bb[(n0 + 2) * bsn] : 0.0h, t3 = n0 + 3 < N ? bb[(n0 + 3) * bsn] : 0.0h;
            half t4 = n0 + 4 < N ? bb[(n0 + 4) * bsn] : 0.0h, t5 = n0 + 5 < N ? bb[(n0 + 5) * bsn] : 0.0h;
            half t6 = n0 + 6 < N ? bb[(n0 + 6) * bsn] : 0.0h, t7 = n0 + 7 < N ? bb[(n0 + 7) * bsn] : 0.0h;
            h = (half8)(t0, t1, t2, t3, t4, t5, t6, t7);
        }
    }
    write_imagef(img, (int2)(nb, z * Kp + k), as_float4(h));
}
#define RB8(y) convert_float8(as_half8(read_imagef(B, smp, (int2)(nx, (y)))))
#define MKS(q) f = RB8(kr + q); c0 = mad((float8)(x0.s##q), f, c0); c1 = mad((float8)(x1.s##q), f, c1); \
    c2 = mad((float8)(x2.s##q), f, c2); c3 = mad((float8)(x3.s##q), f, c3);
__kernel void bg8(__global const T0 *a, __read_only image2d_t B, __global U0 *c, int B1, int M, int K, int N, int Kp,
                  int ao, int as0, int as1, int asm_, int co, int cs0, int cs1, int csm, int csn)
{
    int nx = (int)get_global_id(0), m0 = (int)get_global_id(1) * 4, n0 = nx * 8;
    int z = (int)get_global_id(2), x = z / B1, yy = z - x * B1;
    if (n0 >= N || m0 >= M) return;
    __global const T0 *ab = a + ao + x * as0 + yy * as1;
    __global const T0 *ar0 = ab + (long)m0 * asm_, *ar1 = ab + (long)min(m0 + 1, M - 1) * asm_;
    __global const T0 *ar2 = ab + (long)min(m0 + 2, M - 1) * asm_, *ar3 = ab + (long)min(m0 + 3, M - 1) * asm_;
    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, f;
    /* as gemm8: the last 8-step may read A past K; the image rows k >= K are zero, so those products are 0 (a masked
     * tail step cost 16 B of registers: 544 vs 528 B; both are above gemm8's 512, i.e. 2 instead of 3 resident waves) */
    const int zb = z * Kp;
    for (int k = 0; k < K; k += 8) {
        int kr = zb + k;
        float8 x0 = convert_float8(vload8(0, ar0 + k)), x1 = convert_float8(vload8(0, ar1 + k));
        float8 x2 = convert_float8(vload8(0, ar2 + k)), x3 = convert_float8(vload8(0, ar3 + k));
        MKS(0) MKS(1) MKS(2) MKS(3) MKS(4) MKS(5) MKS(6) MKS(7)
    }
    __global U0 *cb = c + co + x * cs0 + yy * cs1;
#define SJ(R, j) if (n0 + j < N) cr[(n0 + j) * csn] = CVU0(c##R.s##j);
#define STR(R) if (m0 + R < M) { __global U0 *cr = cb + (long)(m0 + R) * csm; \
        if (csn == 1 && n0 + 8 <= N) vstore8(CVT8(U0)(c##R), 0, cr + n0); \
        else { SJ(R, 0) SJ(R, 1) SJ(R, 2) SJ(R, 3) SJ(R, 4) SJ(R, 5) SJ(R, 6) SJ(R, 7) } }
    STR(0) STR(1) STR(2) STR(3)
}
//@@ convts
// conv_transpose2d with stride == kernel, no padding / dilation, groups 1 (DPT / CLIPSeg upsampling heads): every
// output pixel has exactly one tap, y[oc][oh][ow] = b[oc] + sum_ic x[ic][oh / S][ow / S] w[ic][oc][oh % S][ow % S];
// one work-item = one pixel x 4 output channels
__kernel void convts(__global const T0 *x, __global const WT *w, __global const float *b, __global U0 *y,
                     int IC, int IH, int IW, int OC, int OH, int OW, int KH, int KW)
{
    int ow = (int)get_global_id(0), oh = (int)get_global_id(1), oc0 = (int)get_global_id(2) * 4;
    if (ow >= OW || oh >= OH || oc0 >= OC) return;
    int ih = oh / KH, kh = oh - ih * KH, iw = ow / KW, kw = ow - iw * KW;
    const int HW = IH * IW, KK = KH * KW;
    __global const T0 *xp = x + ih * IW + iw;
    __global const WT *wp = w + (long)oc0 * KK + kh * KW + kw;
    const int o1 = min(oc0 + 1, OC - 1) - oc0, o2 = min(oc0 + 2, OC - 1) - oc0, o3 = min(oc0 + 3, OC - 1) - oc0;
    float a0 = b[oc0], a1 = b[oc0 + o1], a2 = b[oc0 + o2], a3 = b[oc0 + o3];
    for (int ic = 0; ic < IC; ic++) {
        float xv = LDF(xp, (long)ic * HW);
        __global const WT *wi = wp + (long)ic * OC * KK;
        a0 = mad(xv, LDF(wi, 0), a0); a1 = mad(xv, LDF(wi, o1 * KK), a1);
        a2 = mad(xv, LDF(wi, o2 * KK), a2); a3 = mad(xv, LDF(wi, o3 * KK), a3);
    }
    const long P = (long)OH * OW, pix = (long)oh * OW + ow;
    y[oc0 * P + pix] = CVU0(a0);
    if (oc0 + 1 < OC) y[(oc0 + 1) * P + pix] = CVU0(a1);
    if (oc0 + 2 < OC) y[(oc0 + 2) * P + pix] = CVU0(a2);
    if (oc0 + 3 < OC) y[(oc0 + 3) * P + pix] = CVU0(a3);
}
//@@ ups
// upsample_nearest (kern_ref.c K_UPSAMPLE_NEAREST, torch 'nearest'): [NC, IH, IW] -> [NC, OH, OW], src = floor(dst * I / O);
// moves elements as they are (ET = the element's bit type). One work-item = one output element.
__kernel void ups(__global const ET *x, __global ET *y, int IH, int IW, int OH, int OW)
{
    int ow = (int)get_global_id(0), oh = (int)get_global_id(1), c = (int)get_global_id(2);
    if (ow >= OW || oh >= OH) return;
    y[((long)c * OH + oh) * OW + ow] = x[((long)c * IH + oh * IH / OH) * IW + ow * IW / OW];
}
//@@ cnn
// Fused CNN path (pass 3, aocl_cnn.c, AOCL_CNN=1). Activations live in "arenas": one buffer per activation width W
// holding 8-channel blocks as 16-byte texels, texel (x = w, y = row0 + (c / 8) * H + h) = channels c..c+7 of pixel
// (h, w) in binary16, rows of Wp texels (Wp = W rounded up to the image pitch alignment). Kernels write the buffer
// (vstore8) and read either an image2d view of it (RDIMG=1: RGBA uint32 texels, cl_khr_image2d_from_buffer; x outside
// [0, W) reads the zero border) or the buffer itself (RDIMG=0, explicit bounds). A channel slice (chunk) is a row
// offset and a channel concat is a set of producers writing adjacent row ranges (zero-copy). Weights: an RGBA uint32
// image, texel (ocb, ((kh * KW + kw) * ICB + icb) * 8 + c) = output channels ocb*8..+7 of input channel icb*8+c.
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
#ifndef RDIMG
#define RDIMG 1
#endif
#if RDIMG
#define XARG __read_only image2d_t
#define LD8(X, Wd, Wp, x, y) as_half8(read_imageui(X, smp, (int2)((x), (y))))
#else
#define XARG __global const half *
#define LD8(X, Wd, Wp, x, y) ((x) >= 0 && (x) < (Wd) ? vload8(0, (X) + ((long)(y) * (Wp) + (x)) * 8) : (half8)0)
#endif
#define ST8(Y, Wp, x, y, v) vstore8((v), 0, (Y) + ((long)(y) * (Wp) + (x)) * 8)
__constant sampler_t smpw = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#ifndef WSMP
#define WSMP smp
#endif
#ifndef WBUF
#define WBUF 0
#endif
#define RW8I(Wt, ocb, k) as_half8(read_imageui(Wt, WSMP, (int2)((ocb), (k))))
#if WBUF
/* weights from the buffer copy of the image (same texel order: texel (ocb, k) at (k * OCB + ocb) * 8 halves) */
#define RW8(Wt, ocb, k) vload8(0, wb + ((k) * OCBW + (ocb)) * 8)
#else
#define RW8(Wt, ocb, k) as_half8(read_imageui(Wt, WSMP, (int2)((ocb), (k))))
#endif
#ifndef TP
#define TP 4
#endif
#ifndef HM
#define HM 0
#endif
#ifndef ACT
#define ACT 0
#endif
#ifndef RES
#define RES 0
#endif
#ifndef HCH
#define HCH 4
#endif
#ifndef PIL
#define PIL 1
#endif
#ifndef OCFAST
#define OCFAST 0
#endif
#ifndef DBG
#define DBG 0
#endif
#ifndef KH
#define KH 1
#define KW 1
#define SH 1
#define SW 1
#define PH 0
#define PW 0
#endif
#if TP == 1
#define REP(M) M(0)
#elif TP == 2
#define REP(M) M(0) M(1)
#elif TP == 3
#define REP(M) M(0) M(1) M(2)
#elif TP == 4
#define REP(M) M(0) M(1) M(2) M(3)
#elif TP == 6
#define REP(M) M(0) M(1) M(2) M(3) M(4) M(5)
#elif TP == 8
#define REP(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#else
#error "cnn: TP"
#endif
/* HM = 0: fp32 products and sums (the _f16 contract's math); HM = 1: half mad, half sums; HM = 2: half mad over
 * chunks of HCH input-channel blocks (HCH * 8 products, never across taps), fp32 sums of the chunks */
#if HM == 0
#define ACC8 float8
#define WV8 float8
#define WCV(h) convert_float8(h)
#define AS(j, c) ((float8)((float)(a##j.s##c)))
#else
#define ACC8 half8
#define WV8 half8
#define WCV(h) (h)
#define AS(j, c) ((half8)(a##j.s##c))
#endif
#define MJ0(j) acc##j = mad(AS(j, 0), wv, acc##j);
#define MJ1(j) acc##j = mad(AS(j, 1), wv, acc##j);
#define MJ2(j) acc##j = mad(AS(j, 2), wv, acc##j);
#define MJ3(j) acc##j = mad(AS(j, 3), wv, acc##j);
#define MJ4(j) acc##j = mad(AS(j, 4), wv, acc##j);
#define MJ5(j) acc##j = mad(AS(j, 5), wv, acc##j);
#define MJ6(j) acc##j = mad(AS(j, 6), wv, acc##j);
#define MJ7(j) acc##j = mad(AS(j, 7), wv, acc##j);
#ifndef WFIRST
#define WFIRST 0
#endif
#ifndef HALFW
#define HALFW 0
#endif
/* NOUNR bit 0: taps not unrolled, bit 1: the input-channel block loop not unrolled (code size probes) */
#ifndef NOUNR
#define NOUNR 0
#endif
#define PRAG(x) _Pragma(#x)
#if NOUNR & 1
#define UNR_T PRAG(unroll 1)
#else
#define UNR_T
#endif
#if NOUNR & 2
#define UNR_I PRAG(unroll 1)
#elif defined(UNRI)
#define UNR_I PRAG(unroll UNRI)
#else
#define UNR_I
#endif
#if HM == 0
#define QS(j, c) ((float8)((float)(q##j.s##c)))
#else
#define QS(j, c) ((half8)(q##j.s##c))
#endif
#define QSEL(j) const half4 q##j = hf ? a##j.hi : a##j.lo;
#define MQ0(j) acc##j = mad(QS(j, 0), wv, acc##j);
#define MQ1(j) acc##j = mad(QS(j, 1), wv, acc##j);
#define MQ2(j) acc##j = mad(QS(j, 2), wv, acc##j);
#define MQ3(j) acc##j = mad(QS(j, 3), wv, acc##j);
#define STEPH(c) wv = WCV(RW8(Wt, ocb, kr + hf + c)); REP(MQ##c)
#if WFIRST
/* all 8 weight texels of the block fetched before the MACs */
#define STEP(c) wv = WCV(w##c); REP(MJ##c)
#define WLOAD half8 w0 = RW8(Wt, ocb, kr), w1 = RW8(Wt, ocb, kr + 1), w2 = RW8(Wt, ocb, kr + 2), w3 = RW8(Wt, ocb, kr + 3), \
    w4 = RW8(Wt, ocb, kr + 4), w5 = RW8(Wt, ocb, kr + 5), w6 = RW8(Wt, ocb, kr + 6), w7 = RW8(Wt, ocb, kr + 7);
#else
#ifndef SGW
#define SGW 0
#endif
#ifndef W16
#define W16 0
#endif
#if W16
/* W16 (with WBUF): weights in an ocb-major buffer copy, texel (ocb, k) at (ocb * KRW + k) * 8 halves; the block's 8
 * texels are 4 vload16 (2 texels per load) issued before the MACs */
#define STEP(c) wv = WCV(w##c); REP(MJ##c)
#define WLOAD half16 wq0 = vload16(0, wb + ((long)ocb * KRW + kr) * 8), wq1 = vload16(0, wb + ((long)ocb * KRW + kr + 2) * 8), \
    wq2 = vload16(0, wb + ((long)ocb * KRW + kr + 4) * 8), wq3 = vload16(0, wb + ((long)ocb * KRW + kr + 6) * 8); \
    const half8 w0 = wq0.lo, w1 = wq0.hi, w2 = wq1.lo, w3 = wq1.hi, w4 = wq2.lo, w5 = wq2.hi, w6 = wq3.lo, w7 = wq3.hi;
#elif SGW
/* SGW: the 8 weight texels of a block are fetched once per 8 lanes (lane l fetches texel l % 8) and broadcast to the
 * sub-group (all lanes of a sub-group share ocb): 1 texture fetch per block instead of 8 */
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define SGB(c) as_half8((uint4)(sub_group_broadcast(myw.x, c), sub_group_broadcast(myw.y, c), sub_group_broadcast(myw.z, c), \
    sub_group_broadcast(myw.w, c)))
#define STEP(c) wv = WCV(SGB(c)); REP(MJ##c)
#define WLOAD const uint4 myw = read_imageui(Wt, smp, (int2)(ocb, kr + (sgl & 7)));
#elif DBG & 2
#define STEP(c) wv = WCV(as_half8((uint4)(kr + c, icb, kr, c))); REP(MJ##c)
#define WLOAD
#else
#define STEP(c) wv = WCV(RW8(Wt, ocb, kr + c)); REP(MJ##c)
#define WLOAD
#endif
#endif
/* conv2d (+ bias, + SiLU if ACT, + residual R if RES) on arenas. Work-item = TP consecutive output pixels (flattened
 * oh * OW + ow, so narrow maps waste no lanes) x 8 output channels (block ocb = global id 1). */
#if DBG & 1
#define LA(j) half8 a##j = as_half8((uint4)(x##j, y##j, icb, 7)); y##j += IH;
#else
#define LA(j) half8 a##j = LD8(X, IW, XWp, x##j, y##j); y##j += IH;
#endif
#define FACC(j) fa##j += convert_float8(acc##j); acc##j = (ACC8)(0);
#ifndef LOOPIC
#define LOOPIC 0
#endif
#define XY(j) int x##j = ox##j + kw, y##j = oy##j + kh; x##j = (y##j >= 0 && y##j < IH) ? x##j : -1; y##j += xrow;
__kernel void cconv(XARG X, int xrow, int IH, int IW, int XWp, int ICB,
                    __read_only image2d_t Wt, __global const float *bias, __global const half *wb,
                    XARG R, int rrow, int RWp,
                    __global half *Y, int yrow, int OH, int OW, int YWp)
{
    /* PIL = 1 (default): the TP pixels of a work-item are T = ceil(P / TP) apart, so for each of them consecutive
     * work-items read / write consecutive pixels (coalesced texture fetches and stores); PIL = 0: TP adjacent pixels */
#if OCFAST
    const int t = (int)get_global_id(1), ocb = (int)get_global_id(0), P = OH * OW;
#else
    const int t = (int)get_global_id(0), ocb = (int)get_global_id(1), P = OH * OW;
#endif
#if PIL
    const int T = (P + TP - 1) / TP, p0 = t, PS = T;
#else
    const int p0 = t * TP, PS = 1;
#endif
    const int OCBW = get_image_width(Wt), KRW = get_image_height(Wt);
#if SGW
    const int sgl = (int)get_sub_group_local_id();
    if (ocb >= OCBW) return;                 /* uniform per sub-group; pixels past P compute clamped and do not store */
#else
    if (p0 >= P || ocb >= OCBW) return;
#endif
#define DECL(j) int oy##j, ox##j; { int p = min(p0 + j * PS, P - 1), oh = p / OW; oy##j = oh * SH - PH; ox##j = (p - oh * OW) * SW - PW; } \
    ACC8 acc##j = (ACC8)(0);
    REP(DECL)
#if HM == 2
#define FDECL(j) float8 fa##j = (float8)(0.0f);
    REP(FDECL)
#endif
    WV8 wv;
#if LOOPIC
    /* LOOPIC: input-channel blocks outer, taps inner: a block's 3 x 3 neighbourhood of the pixel tile is re-read by the
     * next tap while it is still in the texture cache (taps outer re-read every block once per tap); weights packed
     * icb-major, k = (icb * KH * KW + tap) * 8 + c */
    int kr = 0;
    UNR_I
    for (int icb = 0; icb < ICB; icb++) {
        const int yb = xrow + icb * IH;
        for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++, kr += 8) {
#define XY2(j) int x##j = ox##j + kw, y##j = oy##j + kh; x##j = (y##j >= 0 && y##j < IH) ? x##j : -1; y##j += yb;
                REP(XY2)
                WLOAD
                REP(LA)
                STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7)
            }
#if HM == 2
        if (icb % HCH == HCH - 1) { REP(FACC) }
#endif
    }
#if HM == 2
    REP(FACC)
#endif
#else
    UNR_T
    for (int kh = 0; kh < KH; kh++)
        UNR_T
        for (int kw = 0; kw < KW; kw++) {
            REP(XY)
            int kr = (kh * KW + kw) * ICB * 8;
            UNR_I
            for (int icb = 0; icb < ICB; icb++, kr += 8) {
                WLOAD
                REP(LA)
#if HALFW
                /* HALFW: the block's 8 weight texels in two loop trips of 4 (at most TP + 4 fetches per trip) */
#pragma unroll 1
                for (int hf = 0; hf < 8; hf += 4) {
                    REP(QSEL)
                    STEPH(0) STEPH(1) STEPH(2) STEPH(3)
                }
#else
                STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7)
#endif
#if HM == 2
                if (icb % HCH == HCH - 1) { REP(FACC) }
#endif
            }
#if HM == 2
            REP(FACC)
#endif
        }
#endif
    const float8 bv = vload8(0, bias + ocb * 8);
#if HM == 2
#define FIN(j) float8 v##j = fa##j + bv;
#else
#define FIN(j) float8 v##j = convert_float8(acc##j) + bv;
#endif
#if ACT
#define ACTF(j) v##j = v##j / (1.0f + exp(-v##j));
#else
#define ACTF(j)
#endif
#if RES
#define RESF(j) v##j += convert_float8(LD8(R, OW, RWp, ow##j, rrow + ocb * OH + oh##j));
#else
#define RESF(j)
#endif
#define OUT(j) if (p0 + j * PS < P) { int oh##j = (p0 + j * PS) / OW, ow##j = p0 + j * PS - oh##j * OW; FIN(j) ACTF(j) RESF(j) \
        ST8(Y, YWp, ow##j, yrow + ocb * OH + oh##j, rnh8(v##j)); }
    REP(OUT)
}
/* cconvk: cconv with split K for maps with few work-items (6 x 10, 12 x 20): the KS work-items along global id 2 of a
 * work-group (local size (l0, l1, KS)) each sum a slice of the input-channel blocks (every tap), park their partial
 * sums in local memory as fp32, and slice 0 adds them in slice order and runs the epilogue (HM 0 / 1). */
#ifndef KS
#define KS 1
#endif
#ifndef KLW
#define KLW 64
#endif
__kernel void cconvk(XARG X, int xrow, int IH, int IW, int XWp, int ICB,
                     __read_only image2d_t Wt, __global const float *bias, __global const half *wb,
                     XARG R, int rrow, int RWp,
                     __global half *Y, int yrow, int OH, int OW, int YWp)
{
    __local float8 part[KLW * TP];
#if OCFAST
    const int t = (int)get_global_id(1), ocb = (int)get_global_id(0), P = OH * OW;
#else
    const int t = (int)get_global_id(0), ocb = (int)get_global_id(1), P = OH * OW;
#endif
    const int T = (P + TP - 1) / TP, p0 = t, PS = T, OCBW = get_image_width(Wt), s = (int)get_local_id(2);
    const int li = (int)(get_local_id(1) * get_local_size(0) + get_local_id(0)), nli = (int)(get_local_size(0) * get_local_size(1));
    const int ok = p0 < P && ocb < OCBW, ocbc = min(ocb, OCBW - 1);
    const int SL = (ICB + KS - 1) / KS, i0 = s * SL, i1 = min(ICB, i0 + SL);
    REP(DECL)
    WV8 wv;
    for (int kh = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++) {
            REP(XY)
#define YSK(j) y##j += i0 * IH;
            REP(YSK)
            int kr = ((kh * KW + kw) * ICB + i0) * 8;
            for (int icb = i0; icb < i1; icb++, kr += 8) {
                REP(LA)
#define STEPK(c) wv = WCV(RW8I(Wt, ocbc, kr + c)); REP(MJ##c)
                STEPK(0) STEPK(1) STEPK(2) STEPK(3) STEPK(4) STEPK(5) STEPK(6) STEPK(7)
            }
        }
#define PST(j) part[(s * nli + li) * TP + j] = convert_float8(acc##j);
    if (s) { REP(PST) }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s || !ok) return;
#define PSUM(j) float8 f##j = convert_float8(acc##j); for (int q = 1; q < KS; q++) f##j += part[(q * nli + li) * TP + j];
    REP(PSUM)
    const float8 bv = vload8(0, bias + ocb * 8);
#define OUTK(j) if (p0 + j * PS < P) { int oh##j = (p0 + j * PS) / OW, ow##j = p0 + j * PS - oh##j * OW; float8 v##j = f##j + bv; \
        ACTF(j) RESF(j) ST8(Y, YWp, ow##j, yrow + ocb * OH + oh##j, rnh8(v##j)); }
    REP(OUTK)
}
/* cconv2 (exploration): cconv with software pipelining (PFA: the next block's activation texels fetched before the
 * current block's MACs; PFW: the next block's 8 weight texels too), two accumulator sets per pixel (ACC2: even / odd
 * input channels, summed at the end; breaks the 8-long dependent mad chains) and an optional subgroup size (SGS:
 * cl_qcom_reqd_sub_group_size "half" / "full"). No residual / chunked-half (HM 2) support. */
#ifndef PFA
#define PFA 0
#endif
#ifndef PFW
#define PFW 0
#endif
#ifndef ACC2
#define ACC2 0
#endif
#if ACC2
#define MB0(j) acc##j = mad(AS(j, 0), w0, acc##j);
#define MB1(j) acb##j = mad(AS(j, 1), w1, acb##j);
#define MB2(j) acc##j = mad(AS(j, 2), w2, acc##j);
#define MB3(j) acb##j = mad(AS(j, 3), w3, acb##j);
#define MB4(j) acc##j = mad(AS(j, 4), w4, acc##j);
#define MB5(j) acb##j = mad(AS(j, 5), w5, acb##j);
#define MB6(j) acc##j = mad(AS(j, 6), w6, acc##j);
#define MB7(j) acb##j = mad(AS(j, 7), w7, acb##j);
#define ADECL2(j) ACC8 acb##j = (ACC8)(0);
#define AFIN2(j) acc##j += acb##j;
#else
#define MB0(j) acc##j = mad(AS(j, 0), w0, acc##j);
#define MB1(j) acc##j = mad(AS(j, 1), w1, acc##j);
#define MB2(j) acc##j = mad(AS(j, 2), w2, acc##j);
#define MB3(j) acc##j = mad(AS(j, 3), w3, acc##j);
#define MB4(j) acc##j = mad(AS(j, 4), w4, acc##j);
#define MB5(j) acc##j = mad(AS(j, 5), w5, acc##j);
#define MB6(j) acc##j = mad(AS(j, 6), w6, acc##j);
#define MB7(j) acc##j = mad(AS(j, 7), w7, acc##j);
#define ADECL2(j)
#define AFIN2(j)
#endif
#if PFW
#define WDECL WV8 w0, w1, w2, w3, w4, w5, w6, w7; half8 v0 = RW8I(Wt, ocb, kr), v1 = RW8I(Wt, ocb, kr + 1), v2 = RW8I(Wt, ocb, kr + 2), \
    v3 = RW8I(Wt, ocb, kr + 3), v4 = RW8I(Wt, ocb, kr + 4), v5 = RW8I(Wt, ocb, kr + 5), v6 = RW8I(Wt, ocb, kr + 6), v7 = RW8I(Wt, ocb, kr + 7);
#define WTAKE w0 = WCV(v0); w1 = WCV(v1); w2 = WCV(v2); w3 = WCV(v3); w4 = WCV(v4); w5 = WCV(v5); w6 = WCV(v6); w7 = WCV(v7); \
    { int kn = icb + 1 < ICB ? kr + 8 : kr; v0 = RW8I(Wt, ocb, kn); v1 = RW8I(Wt, ocb, kn + 1); v2 = RW8I(Wt, ocb, kn + 2); \
      v3 = RW8I(Wt, ocb, kn + 3); v4 = RW8I(Wt, ocb, kn + 4); v5 = RW8I(Wt, ocb, kn + 5); v6 = RW8I(Wt, ocb, kn + 6); v7 = RW8I(Wt, ocb, kn + 7); }
#define WGET(c)
#else
#define WDECL WV8 w0, w1, w2, w3, w4, w5, w6, w7;
#define WTAKE
#define WGET(c) w##c = WCV(RW8I(Wt, ocb, kr + c));
#endif
#if PFA
#define ADECLP(j) half8 a##j, n##j = LD8(X, IW, XWp, x##j, y##j); y##j += IH;
#define ATAKE(j) a##j = n##j; if (icb + 1 < ICB) { n##j = LD8(X, IW, XWp, x##j, y##j); y##j += IH; }
#else
#define ADECLP(j) half8 a##j;
#define ATAKE(j) a##j = LD8(X, IW, XWp, x##j, y##j); y##j += IH;
#endif
#ifdef SGS
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define SGATTR __attribute__((qcom_reqd_sub_group_size(SGS)))
#else
#define SGATTR
#endif
SGATTR __kernel void cconv2(XARG X, int xrow, int IH, int IW, int XWp, int ICB,
                     __read_only image2d_t Wt, __global const float *bias,
                     XARG R, int rrow, int RWp,
                     __global half *Y, int yrow, int OH, int OW, int YWp)
{
#if OCFAST
    const int t = (int)get_global_id(1), ocb = (int)get_global_id(0), P = OH * OW;
#else
    const int t = (int)get_global_id(0), ocb = (int)get_global_id(1), P = OH * OW;
#endif
    const int T = (P + TP - 1) / TP, p0 = t, PS = T;
    if (p0 >= P || ocb >= get_image_width(Wt)) return;
    REP(DECL)
    REP(ADECL2)
    for (int kh = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++) {
            REP(XY)
            int kr = (kh * KW + kw) * ICB * 8;
            REP(ADECLP)
            WDECL
            for (int icb = 0; icb < ICB; icb++, kr += 8) {
                REP(ATAKE)
                WTAKE
                WGET(0) REP(MB0) WGET(1) REP(MB1) WGET(2) REP(MB2) WGET(3) REP(MB3)
                WGET(4) REP(MB4) WGET(5) REP(MB5) WGET(6) REP(MB6) WGET(7) REP(MB7)
            }
        }
    REP(AFIN2)
    const float8 bv = vload8(0, bias + ocb * 8);
    REP(OUT)
}
/* cconvl: cconv with the weights staged in local memory (WLOC): the work-group (WLX pixel tiles x WLY output-channel
 * blocks) fetches the texels of 8 input-channel blocks per output-channel block once (64 x 16 B) and every work-item
 * reads them from local memory (one broadcast address per block row), instead of 8 texture fetches per block each.
 * No early return (barriers): out-of-range work-items compute clamped pixels and do not store. */
#ifndef WLY
#define WLY 1
#endif
__kernel void cconvl(XARG X, int xrow, int IH, int IW, int XWp, int ICB,
                     __read_only image2d_t Wt, __global const float *bias,
                     XARG R, int rrow, int RWp,
                     __global half *Y, int yrow, int OH, int OW, int YWp)
{
    __local uint4 wl[WLY * 64];
    const int t = (int)get_global_id(0), ocb = (int)get_global_id(1), P = OH * OW, OCB = get_image_width(Wt);
    const int lx = (int)get_local_id(0), ly = (int)get_local_id(1), nl = (int)(get_local_size(0) * get_local_size(1));
    const int lid = ly * (int)get_local_size(0) + lx, ocb0 = (int)(get_group_id(1) * get_local_size(1));
#if PIL
    const int T = (P + TP - 1) / TP, p0 = t, PS = T;
#else
    const int p0 = t * TP, PS = 1;
#endif
    REP(DECL)
#if HM == 2
    REP(FDECL)
#endif
    WV8 wv;
    __local const uint4 *wp = wl + ly * 64;
    for (int kh = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++) {
            REP(XY)
            const int kt = (kh * KW + kw) * ICB * 8;
            for (int ib = 0; ib < ICB; ib += 8) {
                const int nb = min(8, ICB - ib);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int q = lid; q < WLY * 64; q += nl) {
                    const int ob = ocb0 + (q >> 6), kk = q & 63;
                    wl[q] = (ob < OCB && kk < nb * 8) ? read_imageui(Wt, smp, (int2)(ob, kt + ib * 8 + kk)) : (uint4)(0);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int icb = 0; icb < nb; icb++) {
                    REP(LA)
#define STEPL(c) wv = WCV(as_half8(wp[icb * 8 + c])); REP(MJ##c)
                    STEPL(0) STEPL(1) STEPL(2) STEPL(3) STEPL(4) STEPL(5) STEPL(6) STEPL(7)
#if HM == 2
                    if (icb % HCH == HCH - 1) { REP(FACC) }
#endif
                }
            }
#if HM == 2
            REP(FACC)
#endif
        }
    if (ocb >= OCB) return;
    const float8 bv = vload8(0, bias + ocb * 8);
    REP(OUT)
}
/* NCHW buffer (T0 = float / half, C channels) -> arena (channels padded to 8 with zeros); work-item = pixel x 8 channels */
__kernel void cimport(__global const T0 *x, int C, int H, int W, __global half *Y, int yrow, int YWp)
{
    const int w = (int)get_global_id(0), r = (int)get_global_id(1), cb = r / H, h = r - cb * H;
    if (w >= W || cb * 8 >= C) return;
    const long HW = (long)H * W;
    __global const T0 *xp = x + (long)cb * 8 * HW + (long)h * W + w;
    const int n = C - cb * 8;
    float8 v = (float8)(LDF(xp, 0), n > 1 ? LDF(xp, HW) : 0.0f, n > 2 ? LDF(xp, 2 * HW) : 0.0f, n > 3 ? LDF(xp, 3 * HW) : 0.0f,
                        n > 4 ? LDF(xp, 4 * HW) : 0.0f, n > 5 ? LDF(xp, 5 * HW) : 0.0f, n > 6 ? LDF(xp, 6 * HW) : 0.0f,
                        n > 7 ? LDF(xp, 7 * HW) : 0.0f);
    ST8(Y, YWp, w, yrow + r, rnh8(v));
}
/* arena -> NCHW buffer (U0 = float / half, C channels) */
__kernel void cexport(XARG X, int xrow, int XWp, int C, int H, int W, __global U0 *y)
{
    const int w = (int)get_global_id(0), r = (int)get_global_id(1), cb = r / H, h = r - cb * H;
    if (w >= W || cb * 8 >= C) return;
    const half8 v = LD8(X, W, XWp, w, xrow + r);
    const long HW = (long)H * W;
    __global U0 *yp = y + (long)cb * 8 * HW + (long)h * W + w;
    const int n = C - cb * 8;
    yp[0] = (U0)v.s0;
    if (n > 1) yp[HW] = (U0)v.s1;
    if (n > 2) yp[2 * HW] = (U0)v.s2;
    if (n > 3) yp[3 * HW] = (U0)v.s3;
    if (n > 4) yp[4 * HW] = (U0)v.s4;
    if (n > 5) yp[5 * HW] = (U0)v.s5;
    if (n > 6) yp[6 * HW] = (U0)v.s6;
    if (n > 7) yp[7 * HW] = (U0)v.s7;
}
/* max pool (NCHW semantics: padding never wins, floor output size) arena -> arena */
__kernel void cpool(XARG X, int xrow, int XWp, int IH, int IW, __global half *Y, int yrow, int YWp, int OH, int OW,
                    int rows, int PKH, int PKW, int PSH, int PSW, int PPH, int PPW)
{
    const int ow = (int)get_global_id(0), r = (int)get_global_id(1), cb = r / OH, oh = r - cb * OH;
    if (ow >= OW || r >= rows) return;
    half8 m = (half8)(-INFINITY);
    for (int kh = 0; kh < PKH; kh++) {
        const int ih = oh * PSH - PPH + kh;
        if (ih < 0 || ih >= IH) continue;
        for (int kw = 0; kw < PKW; kw++) {
            const int iw = ow * PSW - PPW + kw;
            if (iw < 0 || iw >= IW) continue;
            m = max(m, LD8(X, IW, XWp, iw, xrow + cb * IH + ih));
        }
    }
    ST8(Y, YWp, ow, yrow + r, m);
}
/* upsample_nearest arena -> arena (torch 'nearest': src = floor(dst * I / O)) */
__kernel void cups(XARG X, int xrow, int XWp, int IH, int IW, __global half *Y, int yrow, int YWp, int OH, int OW, int rows)
{
    const int ow = (int)get_global_id(0), r = (int)get_global_id(1), cb = r / OH, oh = r - cb * OH;
    if (ow >= OW || r >= rows) return;
    ST8(Y, YWp, ow, yrow + r, LD8(X, IW, XWp, ow * IW / OW, xrow + cb * IH + oh * IH / OH));
}
/* elementwise on arena regions (unfused silu / add, concat copies): OPC 0 copy, 14 silu, 1 add */
__kernel void cew(XARG A, int arow, int AWp, XARG B, int brow, int BWp, __global half *Y, int yrow, int YWp, int W, int rows)
{
    const int w = (int)get_global_id(0), r = (int)get_global_id(1);
    if (w >= W || r >= rows) return;
    float8 a = convert_float8(LD8(A, W, AWp, w, arow + r));
#if OPC == 14
    a = a / (1.0f + exp(-a));
#elif OPC == 1
    a += convert_float8(LD8(B, W, BWp, w, brow + r));
#endif
    ST8(Y, YWp, w, yrow + r, rnh8(a));
}
