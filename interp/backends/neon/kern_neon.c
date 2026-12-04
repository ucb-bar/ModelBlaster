/* AArch64 NEON kernels of the k3ir runtime (Cortex-A78C / Cortex-A55, Armv8.2-A + dotprod + fp16), the Arm counterpart
 * of kern_opt.c / kern_f16.c (RVV + IME on the K3). Same entry points, so k3ir.c / k3mm.c dispatch unchanged:
 *   k3_opt_prepare / k3_opt_run   ops whose float operands are fp32 (impl 1)
 *   k3_f16_prepare / k3_f16_run   ops with binary16 storage (impl 5), ModelBlaster's _f16 contract
 * Numerics. Exact (byte-identical to kern_ref.c, verified by --check): the int8 kinds (sdot GEMM, int32 accumulation,
 * the reference's fp64 dequantisation, one fp32 bias add, one RNE rounding to binary16), quantize_rows_s8 (FCVTAS =
 * roundf), im2col, copies, casts, add / mul / mul_scalar / relu / ewise2 / ewise_scalar (fp32 op + one RNE narrowing),
 * binary16 unary transcendental ops (65536-entry tables built with the reference's libm calls), layer_norm (fp64 sums;
 * exact unless the fp64 sum order matters, see k3_f16_exact_kind). Not exact (fp32 islands, as on the K3): softmax,
 * rms_norm, silu_mul, rope_half (exact), bmm_strided / matmul / sdpa / conv2d (fp32 FMA GEMM, different summation order),
 * fp32-storage transcendental ops. Opt-in (--neon-h16 1|2|3 or NEON_H16 at prepare): binary16 linears on fp16 FMLA
 * (fp16 / blocked fp32 / fp32 accumulation, not exact), fused into them in graphs that use them: the next op's LUT or
 * residual add (exact), sibling linears on the same input (exact), small fused attention heads (fp32 island).
 * Threads: mbpi_parallel (k3ir.c pool or the k3mm team of the calling thread). */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"

#define IN(i) mbpi_ptr(g, op->in[i])
#define OUT(i) mbpi_ptr(g, op->out[i])
#define P(i) (op->ip[i])
#define DT(id) (g->t[id].dtype)

int k3_par_min = 32768;
int k3_neon_gemm_cfg = 0;          /* --neon-gemm bits (timing probes, outputs wrong): 1 skip the epilogue, 2 skip the A pack */
int k3_neon_f16math = 0;           /* --f16-math 1: fp16 FMLA attention / bmm (opt-in numerics) */
int k3_neon_lut = 1;               /* --neon-lut 0: vector math instead of binary16 tables (exactness off) */
int k3_neon_mc = 0, k3_neon_nc = 0; /* --neon-mc / --neon-nc: m / n panels per GEMM unit (0 auto) */
extern int k3_check_on;

typedef struct { mbpi_graph *g; mbpi_op *op; void *x; } opctx;

static void *amalloc(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 128)) { fprintf(stderr, "k3ir neon: out of memory (%zu)\n", n); exit(5); }
    return p;
}

static void par(int64_t n, int64_t work, mbpi_range_fn fn, void *ctx, int64_t grain)
{
    if (work < k3_par_min || n < 2 || mbpi_pool_size() == 1) fn(ctx, 0, n, 0);
    else mbpi_parallel(n, grain < 1 ? 1 : grain, fn, ctx);
}

/* ---- binary16 <-> fp32 -------------------------------------------------------------------------------------- */
static inline float32x4_t ldh4(const uint16_t *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
static inline void sth4(uint16_t *p, float32x4_t v) { vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v))); }
static inline float h2f(uint16_t h) { float16x4_t v = vreinterpret_f16_u16(vdup_n_u16(h)); return vgetq_lane_f32(vcvt_f32_f16(v), 0); }
static inline uint16_t f2h(float f) { return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0); }
/* load / store 4 floats of a tensor that is fp32 or binary16 */
static inline float32x4_t ldx4(const void *p, int h, int64_t i) { return h ? ldh4((const uint16_t *)p + i) : vld1q_f32((const float *)p + i); }
static inline void stx4(void *p, int h, int64_t i, float32x4_t v) { if (h) sth4((uint16_t *)p + i, v); else vst1q_f32((float *)p + i, v); }
static inline float ldx1(const void *p, int h, int64_t i) { return h ? h2f(((const uint16_t *)p)[i]) : ((const float *)p)[i]; }
static inline void stx1(void *p, int h, int64_t i, float v) { if (h) ((uint16_t *)p)[i] = f2h(v); else ((float *)p)[i] = v; }
static void widen(float *d, const void *s, int h, int64_t n)
{
    if (!h) { memcpy(d, s, (size_t)n * 4); return; }
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(d + i, ldh4((const uint16_t *)s + i));
    for (; i < n; i++) d[i] = h2f(((const uint16_t *)s)[i]);
}
void k3_f16_convert(const void *src, void *dst, int64_t n, int dir)
{
    int64_t i = 0;
    if (dir == 0) { widen(dst, src, 1, n); return; }
    for (; i + 4 <= n; i += 4) sth4((uint16_t *)dst + i, vld1q_f32((const float *)src + i));
    for (; i < n; i++) ((uint16_t *)dst)[i] = f2h(((const float *)src)[i]);
}
/* weight j of an op as fp32 (binary16 weights widened once, exact) */
static const float *wf(mbpi_op *op, int j)
{
    if (!op->wp[j]) return NULL;
    if (!((op->ip[K3_IP_WF16] >> j) & 1)) return op->wp[j];
    if (!op->wf32[j]) {
        const int64_t n = op->ip[K3_IP_WN + j];
        float *b = amalloc((size_t)n * 4);
        widen(b, op->wp[j], 1, n);
        op->wf32[j] = b;
    }
    return op->wf32[j];
}

/* ==================================================================================== int8 GEMM (sdot) ======== */
/* C[m, n] = dq(sum_k A[m, k] W[n, k]) with the reference epilogue. Weights packed at load time into panels of NR = 12
 * columns, [panel][k4][12 columns][4 k]; activations packed per call into panels of MR = 8 rows, [panel][k4][8][4].
 * Micro-kernel 8 x 12: 24 int32x4 accumulators, per k4 two A and three B q-registers, 24 SDOT (by element). */
#define MR 8
#define NR 12
typedef struct {
    int8_t *bp;              /* packed weights */
    double *wsd;             /* w_scale as double, Np */
    float *bias;             /* Np (zeros when absent) */
    int has_bias;
    int64_t N, Np, K, Kp, N0, N1, N2;
    int8_t *ap;              /* packed activations (this op's scratch) */
    int64_t apcap;
    float *wsf;              /* w_scale fp32, Np (--epi-f32) */
    float *rs32;             /* row scales widened (binary16 row_scale tensors) */
    int64_t rscap;
    int ci_ones;             /* fused quantize: column scales are a const tensor of ones */
    int qop, iop;            /* fused producers (k3_neon_fuse): quantize_rows_s8 / im2col op index, -1 none */
    float *rsq;              /* fused quantize: row scales computed in the pack phase */
    int64_t rsqcap;
} gemm_t;

static int64_t rup(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

static int gemm_prepare(mbpi_graph *g, mbpi_op *op)
{
    (void)g;
    gemm_t *G = calloc(1, sizeof *G);
    G->K = P(1);
    if (op->kind == K_LINEAR3_DQ_S8) { G->N0 = P(2); G->N1 = P(3); G->N2 = P(4); }
    else { G->N0 = P(2); G->N1 = G->N2 = 0; }
    G->N = G->N0 + G->N1 + G->N2;
    G->Kp = rup(G->K, 4);
    G->Np = rup(G->N, NR);
    G->qop = G->iop = -1;
    const int8_t *W = op->wp[0];
    G->bp = amalloc((size_t)(G->Np * G->Kp));
    for (int64_t p = 0; p < G->Np / NR; p++)
        for (int64_t k4 = 0; k4 < G->Kp / 4; k4++)
            for (int c = 0; c < NR; c++)
                for (int j = 0; j < 4; j++) {
                    const int64_t n = p * NR + c, k = k4 * 4 + j;
                    G->bp[((p * (G->Kp / 4) + k4) * NR + c) * 4 + j] = n < G->N && k < G->K ? W[n * G->K + k] : 0;
                }
    const float *ws = wf(op, 2), *b = wf(op, 1);
    G->wsd = amalloc((size_t)G->Np * 8);
    G->bias = amalloc((size_t)G->Np * 4);
    G->has_bias = b != NULL;
    G->wsf = amalloc((size_t)G->Np * 4);
    for (int64_t n = 0; n < G->Np; n++) G->wsf[n] = n < G->N ? ws[n] : 0.0f;
    for (int64_t n = 0; n < G->Np; n++) {
        G->wsd[n] = n < G->N ? (double)ws[n] : 0.0;
        G->bias[n] = n < G->N && b ? b[n] : 0.0f;
    }
    op->prep.wpack = G;
    return 1;
}

static void kern_8x12(const int8_t *a, const int8_t *b, int64_t nk4, int32_t *c)
{
    int32x4_t c00 = vdupq_n_s32(0), c01 = c00, c02 = c00, c10 = c00, c11 = c00, c12 = c00, c20 = c00, c21 = c00,
              c22 = c00, c30 = c00, c31 = c00, c32 = c00, c40 = c00, c41 = c00, c42 = c00, c50 = c00, c51 = c00,
              c52 = c00, c60 = c00, c61 = c00, c62 = c00, c70 = c00, c71 = c00, c72 = c00;
    for (int64_t i = 0; i < nk4; i++) {
        const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
        const int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16), b2 = vld1q_s8(b + 32);
        c00 = vdotq_laneq_s32(c00, b0, a0, 0); c01 = vdotq_laneq_s32(c01, b1, a0, 0); c02 = vdotq_laneq_s32(c02, b2, a0, 0);
        c10 = vdotq_laneq_s32(c10, b0, a0, 1); c11 = vdotq_laneq_s32(c11, b1, a0, 1); c12 = vdotq_laneq_s32(c12, b2, a0, 1);
        c20 = vdotq_laneq_s32(c20, b0, a0, 2); c21 = vdotq_laneq_s32(c21, b1, a0, 2); c22 = vdotq_laneq_s32(c22, b2, a0, 2);
        c30 = vdotq_laneq_s32(c30, b0, a0, 3); c31 = vdotq_laneq_s32(c31, b1, a0, 3); c32 = vdotq_laneq_s32(c32, b2, a0, 3);
        c40 = vdotq_laneq_s32(c40, b0, a1, 0); c41 = vdotq_laneq_s32(c41, b1, a1, 0); c42 = vdotq_laneq_s32(c42, b2, a1, 0);
        c50 = vdotq_laneq_s32(c50, b0, a1, 1); c51 = vdotq_laneq_s32(c51, b1, a1, 1); c52 = vdotq_laneq_s32(c52, b2, a1, 1);
        c60 = vdotq_laneq_s32(c60, b0, a1, 2); c61 = vdotq_laneq_s32(c61, b1, a1, 2); c62 = vdotq_laneq_s32(c62, b2, a1, 2);
        c70 = vdotq_laneq_s32(c70, b0, a1, 3); c71 = vdotq_laneq_s32(c71, b1, a1, 3); c72 = vdotq_laneq_s32(c72, b2, a1, 3);
        a += 32;
        b += 48;
    }
    vst1q_s32(c + 0, c00); vst1q_s32(c + 4, c01); vst1q_s32(c + 8, c02);
    vst1q_s32(c + 12, c10); vst1q_s32(c + 16, c11); vst1q_s32(c + 20, c12);
    vst1q_s32(c + 24, c20); vst1q_s32(c + 28, c21); vst1q_s32(c + 32, c22);
    vst1q_s32(c + 36, c30); vst1q_s32(c + 40, c31); vst1q_s32(c + 44, c32);
    vst1q_s32(c + 48, c40); vst1q_s32(c + 52, c41); vst1q_s32(c + 56, c42);
    vst1q_s32(c + 60, c50); vst1q_s32(c + 64, c51); vst1q_s32(c + 68, c52);
    vst1q_s32(c + 72, c60); vst1q_s32(c + 76, c61); vst1q_s32(c + 80, c62);
    vst1q_s32(c + 84, c70); vst1q_s32(c + 88, c71); vst1q_s32(c + 92, c72);
}


/* Cortex-A55 variant of kern_8x12: the in-order A55 issues a 128-bit load in two load slots that block the SIMD pipe;
 * here every q operand is built from a 64-bit "ldr d" + a GPR "ldr x" + "ins v.d[1]" (dual-issued with SDOT), loads of
 * the next k4's operands are interleaved with the current SDOT groups (B column-major groups, A and B2 double-buffered,
 * unrolled by two). Reads up to 80 bytes past the panels (buffers carry 128 bytes of slack). */
static void kern_8x12_a55(const int8_t *a, const int8_t *b, int64_t nk4, int32_t *c)
{
    if (nk4 <= 0) { memset(c, 0, MR * NR * 4); return; }
    /* the prologue loads k4 0; every half consumes one k4 and loads the next */
    __asm__ volatile(
        "movi v8.4s, #0\n\t"
        "mov v9.16b, v8.16b\n\t"
        "mov v10.16b, v8.16b\n\t"
        "mov v11.16b, v8.16b\n\t"
        "mov v12.16b, v8.16b\n\t"
        "mov v13.16b, v8.16b\n\t"
        "mov v14.16b, v8.16b\n\t"
        "mov v15.16b, v8.16b\n\t"
        "mov v16.16b, v8.16b\n\t"
        "mov v17.16b, v8.16b\n\t"
        "mov v18.16b, v8.16b\n\t"
        "mov v19.16b, v8.16b\n\t"
        "mov v20.16b, v8.16b\n\t"
        "mov v21.16b, v8.16b\n\t"
        "mov v22.16b, v8.16b\n\t"
        "mov v23.16b, v8.16b\n\t"
        "mov v24.16b, v8.16b\n\t"
        "mov v25.16b, v8.16b\n\t"
        "mov v26.16b, v8.16b\n\t"
        "mov v27.16b, v8.16b\n\t"
        "mov v28.16b, v8.16b\n\t"
        "mov v29.16b, v8.16b\n\t"
        "mov v30.16b, v8.16b\n\t"
        "mov v31.16b, v8.16b\n\t"
        "ldr q0, [%[a]]\n\t"
        "ldr q1, [%[a], #16]\n\t"
        "ldr q2, [%[b]]\n\t"
        "ldr q3, [%[b], #16]\n\t"
        "ldr q4, [%[b], #32]\n\t"
        "add %[a], %[a], #32\n\t"
        "add %[b], %[b], #48\n\t"
        "cmp %[n], #2\n\t"
        "b.lt 2f\n\t"
        "1:\n\t"
        "sdot v8.4s, v2.16b, v0.4b[0]\n\t"
        "ldr d5, [%[a]]\n\t"
        "sdot v11.4s, v2.16b, v0.4b[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "sdot v14.4s, v2.16b, v0.4b[2]\n\t"
        "ins v5.d[1], x9\n\t"
        "sdot v17.4s, v2.16b, v0.4b[3]\n\t"
        "ldr d6, [%[a], #16]\n\t"
        "sdot v20.4s, v2.16b, v1.4b[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "sdot v23.4s, v2.16b, v1.4b[1]\n\t"
        "ins v6.d[1], x10\n\t"
        "sdot v26.4s, v2.16b, v1.4b[2]\n\t"
        "sdot v29.4s, v2.16b, v1.4b[3]\n\t"
        "sdot v9.4s, v3.16b, v0.4b[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "sdot v12.4s, v3.16b, v0.4b[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "sdot v15.4s, v3.16b, v0.4b[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "sdot v18.4s, v3.16b, v0.4b[3]\n\t"
        "ldr d7, [%[b], #32]\n\t"
        "sdot v21.4s, v3.16b, v1.4b[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "sdot v24.4s, v3.16b, v1.4b[1]\n\t"
        "ins v7.d[1], x12\n\t"
        "sdot v27.4s, v3.16b, v1.4b[2]\n\t"
        "sdot v30.4s, v3.16b, v1.4b[3]\n\t"
        "sdot v10.4s, v4.16b, v0.4b[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "sdot v13.4s, v4.16b, v0.4b[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "sdot v16.4s, v4.16b, v0.4b[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "sdot v19.4s, v4.16b, v0.4b[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "sdot v22.4s, v4.16b, v1.4b[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "sdot v25.4s, v4.16b, v1.4b[1]\n\t"
        "sdot v28.4s, v4.16b, v1.4b[2]\n\t"
        "sdot v31.4s, v4.16b, v1.4b[3]\n\t"
        "sdot v8.4s, v2.16b, v5.4b[0]\n\t"
        "ldr d0, [%[a]]\n\t"
        "sdot v11.4s, v2.16b, v5.4b[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "sdot v14.4s, v2.16b, v5.4b[2]\n\t"
        "ins v0.d[1], x9\n\t"
        "sdot v17.4s, v2.16b, v5.4b[3]\n\t"
        "ldr d1, [%[a], #16]\n\t"
        "sdot v20.4s, v2.16b, v6.4b[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "sdot v23.4s, v2.16b, v6.4b[1]\n\t"
        "ins v1.d[1], x10\n\t"
        "sdot v26.4s, v2.16b, v6.4b[2]\n\t"
        "sdot v29.4s, v2.16b, v6.4b[3]\n\t"
        "sdot v9.4s, v3.16b, v5.4b[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "sdot v12.4s, v3.16b, v5.4b[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "sdot v15.4s, v3.16b, v5.4b[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "sdot v18.4s, v3.16b, v5.4b[3]\n\t"
        "ldr d4, [%[b], #32]\n\t"
        "sdot v21.4s, v3.16b, v6.4b[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "sdot v24.4s, v3.16b, v6.4b[1]\n\t"
        "ins v4.d[1], x12\n\t"
        "sdot v27.4s, v3.16b, v6.4b[2]\n\t"
        "sdot v30.4s, v3.16b, v6.4b[3]\n\t"
        "sdot v10.4s, v7.16b, v5.4b[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "sdot v13.4s, v7.16b, v5.4b[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "sdot v16.4s, v7.16b, v5.4b[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "sdot v19.4s, v7.16b, v5.4b[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "sdot v22.4s, v7.16b, v6.4b[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "sdot v25.4s, v7.16b, v6.4b[1]\n\t"
        "sdot v28.4s, v7.16b, v6.4b[2]\n\t"
        "sdot v31.4s, v7.16b, v6.4b[3]\n\t"
        "sub %[n], %[n], #2\n\t"
        "cmp %[n], #2\n\t"
        "b.ge 1b\n\t"
        "2:\n\t"
        "cbz %[n], 3f\n\t"
        "sdot v8.4s, v2.16b, v0.4b[0]\n\t"
        "ldr d5, [%[a]]\n\t"
        "sdot v11.4s, v2.16b, v0.4b[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "sdot v14.4s, v2.16b, v0.4b[2]\n\t"
        "ins v5.d[1], x9\n\t"
        "sdot v17.4s, v2.16b, v0.4b[3]\n\t"
        "ldr d6, [%[a], #16]\n\t"
        "sdot v20.4s, v2.16b, v1.4b[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "sdot v23.4s, v2.16b, v1.4b[1]\n\t"
        "ins v6.d[1], x10\n\t"
        "sdot v26.4s, v2.16b, v1.4b[2]\n\t"
        "sdot v29.4s, v2.16b, v1.4b[3]\n\t"
        "sdot v9.4s, v3.16b, v0.4b[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "sdot v12.4s, v3.16b, v0.4b[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "sdot v15.4s, v3.16b, v0.4b[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "sdot v18.4s, v3.16b, v0.4b[3]\n\t"
        "ldr d7, [%[b], #32]\n\t"
        "sdot v21.4s, v3.16b, v1.4b[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "sdot v24.4s, v3.16b, v1.4b[1]\n\t"
        "ins v7.d[1], x12\n\t"
        "sdot v27.4s, v3.16b, v1.4b[2]\n\t"
        "sdot v30.4s, v3.16b, v1.4b[3]\n\t"
        "sdot v10.4s, v4.16b, v0.4b[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "sdot v13.4s, v4.16b, v0.4b[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "sdot v16.4s, v4.16b, v0.4b[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "sdot v19.4s, v4.16b, v0.4b[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "sdot v22.4s, v4.16b, v1.4b[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "sdot v25.4s, v4.16b, v1.4b[1]\n\t"
        "sdot v28.4s, v4.16b, v1.4b[2]\n\t"
        "sdot v31.4s, v4.16b, v1.4b[3]\n\t"
        "3:\n\t"
        "st1 {v8.4s, v9.4s, v10.4s}, [%[c]], #48\n\t"
        "st1 {v11.4s, v12.4s, v13.4s}, [%[c]], #48\n\t"
        "st1 {v14.4s, v15.4s, v16.4s}, [%[c]], #48\n\t"
        "st1 {v17.4s, v18.4s, v19.4s}, [%[c]], #48\n\t"
        "st1 {v20.4s, v21.4s, v22.4s}, [%[c]], #48\n\t"
        "st1 {v23.4s, v24.4s, v25.4s}, [%[c]], #48\n\t"
        "st1 {v26.4s, v27.4s, v28.4s}, [%[c]], #48\n\t"
        "st1 {v29.4s, v30.4s, v31.4s}, [%[c]], #48\n\t"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(nk4), [c] "+r"(c)
        :
        : "memory", "cc", "x9", "x10", "x11", "x12", "x13", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

/* core kind of the calling thread: Cortex-A55 (MIDR part 0xd05) runs kern_8x12_a55; --neon-kern 0 / 1 forces one */
int k3_neon_kern = -1;
static int g_part[64];
static pthread_once_t g_part_once = PTHREAD_ONCE_INIT;
static void read_parts(void)
{
    for (int c = 0; c < 64; c++) {
        char p[128];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
        FILE *f = fopen(p, "r");
        unsigned long v = 0;
        if (f) { if (fscanf(f, "%lx", &v) != 1) v = 0; fclose(f); }
        g_part[c] = (int)((v >> 4) & 0xfff);
    }
}
static __thread int t_a55 = -1;
static inline int use_a55(void)
{
    if (k3_neon_kern >= 0) return k3_neon_kern == 1;
    if (t_a55 < 0) {
        extern int sched_getcpu(void);
        pthread_once(&g_part_once, read_parts);
        const int c = sched_getcpu();
        t_a55 = c >= 0 && c < 64 && g_part[c] == 0xd05;
    }
    return t_a55;
}
static inline void kern_i8(const int8_t *a, const int8_t *b, int64_t nk4, int32_t *c)
{
    if (use_a55()) kern_8x12_a55(a, b, nk4, c); else kern_8x12(a, b, nk4, c);
}

typedef struct {
    mbpi_graph *g;
    mbpi_op *op;
    gemm_t *G;
    const int8_t *A;
    const float *rs;
    void *out[3];
    int oh[3];
    const void *add;
    int addh;
    int64_t M, mP, nP, mcp, ncp, nmu, nnu;
} gemm_run_t;


/* one quantised row, the reference arithmetic: v = x * ci (ci NULL: all ones, v = x exactly), s = amax / 127, inv = 1 / s,
 * q = sat8(FCVTAS(v * inv)). |v * inv| <= 127 for finite rows (v <= amax), so the saturating narrows equal the
 * reference clamp; NaN / Inf rows are outside the contract (reference: NaN -> -127, here 0). vbuf: K floats scratch. */
static float q_row(const void *x, int xh, const float *ci, int64_t K, float *vbuf, int8_t *y)
{
    int64_t k = 0;
    float amax;
    const float *v = vbuf;
    if (xh && !ci) {
        const float16_t *h = x;
        float16x8_t mx = vdupq_n_f16(0);
        for (; k + 8 <= K; k += 8) mx = vmaxq_f16(mx, vabsq_f16(vld1q_f16(h + k)));
        amax = (float)vmaxvq_f16(mx);
        for (; k < K; k++) { const float a = fabsf(h2f(((const uint16_t *)x)[k])); if (a > amax) amax = a; }
    } else if (!xh && !ci) {
        v = x;
        float32x4_t mx = vdupq_n_f32(0);
        for (; k + 4 <= K; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(v + k)));
        amax = vmaxvq_f32(mx);
        for (; k < K; k++) { const float a = fabsf(v[k]); if (a > amax) amax = a; }
    } else {
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0;
        for (; k + 8 <= K; k += 8) {
            const float32x4_t a = vmulq_f32(ldx4(x, xh, k), vld1q_f32(ci + k)), b = vmulq_f32(ldx4(x, xh, k + 4), vld1q_f32(ci + k + 4));
            vst1q_f32(vbuf + k, a); vst1q_f32(vbuf + k + 4, b);
            m0 = vmaxq_f32(m0, vabsq_f32(a)); m1 = vmaxq_f32(m1, vabsq_f32(b));
        }
        amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        for (; k < K; k++) { vbuf[k] = ldx1(x, xh, k) * ci[k]; const float a = fabsf(vbuf[k]); if (a > amax) amax = a; }
    }
    const float s = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
    const float32x4_t vi = vdupq_n_f32(inv);
    k = 0;
    if (xh && !ci) {
        const float16_t *h = x;
        for (; k + 8 <= K; k += 8) {
            const float16x8_t a = vld1q_f16(h + k);
            const int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(a)), vi));
            const int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vcvt_high_f32_f16(a), vi));
            vst1_s8(y + k, vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
        }
        for (; k < K; k++) { float q = roundf(h2f(((const uint16_t *)x)[k]) * inv); q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q; y[k] = (int8_t)q; }
        return s;
    }
    for (; k + 8 <= K; k += 8) {
        const int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(v + k), vi));
        const int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(v + k + 4), vi));
        vst1_s8(y + k, vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
    }
    for (; k < K; k++) { float q = roundf(v[k] * inv); q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q; y[k] = (int8_t)q; }
    return s;
}

/* 8 int8 rows (NULL = zero row) -> one packed A panel [k4][8][4], Kp = K rounded up to 4 */
static void pack_rows8(const int8_t *const *rows, int64_t K, int64_t Kp, int8_t *d)
{
    int64_t k = 0;
    for (; k + 16 <= K; k += 16) {
        int32x4_t v[MR];
        for (int r = 0; r < MR; r++) v[r] = rows[r] ? vreinterpretq_s32_s8(vld1q_s8(rows[r] + k)) : vdupq_n_s32(0);
        const int32x4_t t0 = vzip1q_s32(v[0], v[1]), t1 = vzip2q_s32(v[0], v[1]), t2 = vzip1q_s32(v[2], v[3]), t3 = vzip2q_s32(v[2], v[3]);
        const int32x4_t t4 = vzip1q_s32(v[4], v[5]), t5 = vzip2q_s32(v[4], v[5]), t6 = vzip1q_s32(v[6], v[7]), t7 = vzip2q_s32(v[6], v[7]);
#define Z1(a, b) vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
#define Z2(a, b) vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b)))
        int32_t *o = (int32_t *)(d + k * MR);
        vst1q_s32(o + 0, Z1(t0, t2)); vst1q_s32(o + 4, Z1(t4, t6)); vst1q_s32(o + 8, Z2(t0, t2)); vst1q_s32(o + 12, Z2(t4, t6));
        vst1q_s32(o + 16, Z1(t1, t3)); vst1q_s32(o + 20, Z1(t5, t7)); vst1q_s32(o + 24, Z2(t1, t3)); vst1q_s32(o + 28, Z2(t5, t7));
#undef Z1
#undef Z2
    }
    for (; k < Kp; k++)
        for (int r = 0; r < MR; r++) d[(k / 4) * MR * 4 + r * 4 + (k & 3)] = rows[r] && k < K ? rows[r][k] : 0;
}

static void apack_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    gemm_run_t *c = vc;
    const gemm_t *G = c->G;
    for (int64_t p = p0; p < p1; p++) {
        const int8_t *rows[MR];
        for (int r = 0; r < MR; r++) rows[r] = p * MR + r < c->M ? c->A + (p * MR + r) * G->K : NULL;
        pack_rows8(rows, G->K, G->Kp, G->ap + p * MR * G->Kp);
    }
}

/* fused producers: rows of the GEMM's A are quantised (and gathered through the im2col addressing) in the pack phase.
 * Exact: the same fp32 values reach the same quantize arithmetic as quant_range. */
static void fqpack_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    gemm_run_t *c = vc;
    mbpi_graph *g = c->g;
    const gemm_t *G = c->G;
    const mbpi_op *q = &g->ops[G->qop];
    const int64_t K = G->K, Kp = G->Kp, M = c->M;
    const int xh = DT(q->in[0]) == DT_F16;
    const size_t xs = xh ? 2 : 4;
    const void *X = mbpi_ptr(g, q->in[0]);
    float *ci = G->ci_ones ? NULL : amalloc((size_t)K * 4), *v = amalloc((size_t)K * 4 + 64);
    uint8_t *gb = G->iop >= 0 ? amalloc((size_t)K * xs + 64) : NULL;
    int8_t *rows = amalloc((size_t)MR * Kp);
    if (ci) widen(ci, mbpi_ptr(g, q->in[1]), DT(q->in[1]) == DT_F16, K);
    const int sh = DT(q->out[1]) == DT_F16;
    const mbpi_op *io = G->iop >= 0 ? &g->ops[G->iop] : NULL;
    for (int64_t p = p0; p < p1; p++) {
        const int8_t *rp[MR];
        for (int r = 0; r < MR; r++) {
            const int64_t m = p * MR + r;
            rp[r] = NULL;
            if (m >= M) continue;
            const void *src = (const uint8_t *)X + m * K * xs;
            if (io) {                              /* the im2col row, gathered in the source's dtype */
                const mbpi_op *op = io;
                const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                              PH = P(9), PW = P(10), DH = P(11), DW = P(12), oh = m / OW, ow = m % OW;
                const uint8_t *x = mbpi_ptr(g, op->in[0]);
                uint8_t *d = gb;
                if (P(13) == 1) {
                    for (int64_t kh = 0; kh < KH; kh++) {
                        const int64_t ih = oh * SH - PH + kh * DH, iw0 = ow * SW - PW;
                        if (DW == 1 && ih >= 0 && ih < IH && iw0 >= 0 && iw0 + KW <= IW) {   /* the kernel row is one span */
                            memcpy(d, x + (ih * IW + iw0) * IC * xs, KW * IC * xs);
                            d += KW * IC * xs;
                            continue;
                        }
                        for (int64_t kw = 0; kw < KW; kw++, d += IC * xs) {
                            const int64_t iw = ow * SW - PW + kw * DW;
                            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + (ih * IW + iw) * IC * xs, IC * xs);
                            else memset(d, 0, IC * xs);
                        }
                    }
                } else {
                    for (int64_t ic = 0; ic < IC; ic++)
                        for (int64_t kh = 0; kh < KH; kh++) {
                            const int64_t ih = oh * SH - PH + kh * DH, iw0 = ow * SW - PW;
                            if (DW == 1 && ih >= 0 && ih < IH && iw0 >= 0 && iw0 + KW <= IW) {   /* one span per (ic, kh) */
                                const uint8_t *q = x + ((ic * IH + ih) * IW + iw0) * xs;
                                if (xs == 2) for (int64_t kw = 0; kw < KW; kw++) ((uint16_t *)d)[kw] = ((const uint16_t *)q)[kw];
                                else memcpy(d, q, KW * xs);
                                d += KW * xs;
                                continue;
                            }
                            for (int64_t kw = 0; kw < KW; kw++, d += xs) {
                                const int64_t iw = ow * SW - PW + kw * DW;
                                if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + ((ic * IH + ih) * IW + iw) * xs, xs);
                                else memset(d, 0, xs);
                            }
                        }
                }
                src = gb;
            }
            const float s = q_row(src, xh, ci, K, v, rows + r * Kp);
            G->rsq[m] = s;
            stx1(mbpi_ptr(g, q->out[1]), sh, m, s);
            rp[r] = rows + r * Kp;
        }
        pack_rows8(rp, K, Kp, G->ap + p * MR * Kp);
    }
    free(ci); free(v); free(gb); free(rows);
}

static inline void seg_store(gemm_run_t *c, int64_t m, int64_t n, float32x4_t y, int nv)
{
    const gemm_t *G = c->G;
    int s = 0;
    int64_t nn = n, w = G->N0;
    if (nn >= G->N0) { s = 1; nn -= G->N0; w = G->N1; if (nn >= G->N1) { s = 2; nn -= G->N1; w = G->N2; } }
    if (nv == 4 && nn + 4 <= w) { stx4(c->out[s], c->oh[s], m * w + nn, y); return; }
    float t[4];
    vst1q_f32(t, y);
    for (int j = 0; j < nv; j++) {
        int64_t q = n + j;
        int ss = 0;
        int64_t ww = G->N0;
        if (q >= G->N0) { ss = 1; q -= G->N0; ww = G->N1; if (q >= G->N1) { ss = 2; q -= G->N1; ww = G->N2; } }
        stx1(c->out[ss], c->oh[ss], m * ww + q, t[j]);
    }
}

extern int k3_neon_epi32;
static void epilogue(gemm_run_t *c, const int32_t *t, int64_t m0, int64_t n0)
{
    const gemm_t *G = c->G;
    const int64_t mr = c->M - m0 < MR ? c->M - m0 : MR, N = G->N, nr = N - n0 < NR ? N - n0 : NR;
    for (int64_t r = 0; r < mr; r++) {
        const int64_t m = m0 + r;
        const double rsd = (double)c->rs[m];
        const float rsf = c->rs[m];
        for (int64_t j = 0; j < nr; j += 4) {
            const int64_t n = n0 + j;
            const int32x4_t acc = vld1q_s32(t + r * NR + j);
            float32x4_t y;
            if (k3_neon_epi32)                    /* opt-in numerics: fp32 dequantisation (one product rounding apart) */
                y = vmulq_f32(vcvtq_f32_s32(acc), vmulq_n_f32(vld1q_f32(G->wsf + n), rsf));
            else {
                const float64x2_t s0 = vmulq_n_f64(vld1q_f64(G->wsd + n), rsd), s1 = vmulq_n_f64(vld1q_f64(G->wsd + n + 2), rsd);
                const float64x2_t p0 = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(acc))), s0);
                const float64x2_t p1 = vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(acc)), s1);
                y = vcvt_high_f32_f64(vcvt_f32_f64(p0), p1);
            }
            if (G->has_bias) y = vaddq_f32(y, vld1q_f32(G->bias + n));
            const int nv = nr - j < 4 ? (int)(nr - j) : 4;
            if (c->add) {
                if (nv == 4) y = vaddq_f32(ldx4(c->add, c->addh, m * N + n), y);
                else {
                    float tt[4];
                    vst1q_f32(tt, y);
                    for (int q = 0; q < nv; q++) tt[q] = ldx1(c->add, c->addh, m * N + n + q) + tt[q];
                    y = vld1q_f32(tt);
                }
            }
            seg_store(c, m, n, y, nv);
        }
    }
}

int k3_neon_epi32 = 0;              /* --epi-f32 1: fp32 epilogue (numerics change, not --check exact) */
int k3_neon_kc = 2048;               /* --neon-kc: K chunk (bytes of a row) when Kp > 2 * kc; 0 off */
static void gemm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    gemm_run_t *c = vc;
    const gemm_t *G = c->G;
    const int64_t nk4 = G->Kp / 4;
    int32_t t[MR * NR] __attribute__((aligned(64)));
    const int kblk = k3_neon_kc > 0 && G->Kp > 2 * k3_neon_kc;
    int32_t *acc = kblk ? amalloc((size_t)c->mcp * c->ncp * MR * NR * 4) : NULL;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t mu = u % c->nmu, nu = u / c->nmu;
        const int64_t mp0 = mu * c->mcp, mp1 = mp0 + c->mcp < c->mP ? mp0 + c->mcp : c->mP;
        const int64_t np0 = nu * c->ncp, np1 = np0 + c->ncp < c->nP ? np0 + c->ncp : c->nP;
        if (!kblk) {
            for (int64_t mp = mp0; mp < mp1; mp++) {
                const int8_t *a = G->ap + mp * MR * G->Kp;
                for (int64_t np = np0; np < np1; np++) {
                    kern_i8(a, G->bp + np * NR * G->Kp, nk4, t);
                    if (!(k3_neon_gemm_cfg & 1)) epilogue(c, t, mp * MR, np * NR);
                }
            }
            continue;
        }
        /* K chunks: A chunk (8 x kc) stays in L1 across the unit's n panels; exact int32 accumulation over chunks */
        const int64_t kc4 = k3_neon_kc / 4, nn = np1 - np0;
        for (int64_t k0 = 0; k0 < nk4; k0 += kc4) {
            const int64_t kn = nk4 - k0 < kc4 ? nk4 - k0 : kc4;
            for (int64_t mp = mp0; mp < mp1; mp++) {
                const int8_t *a = G->ap + mp * MR * G->Kp + k0 * MR * 4;
                for (int64_t np = np0; np < np1; np++) {
                    int32_t *ac = acc + ((mp - mp0) * nn + (np - np0)) * MR * NR;
                    if (k0 == 0) kern_i8(a, G->bp + np * NR * G->Kp, kn, ac);
                    else {
                        kern_i8(a, G->bp + np * NR * G->Kp + k0 * NR * 4, kn, t);
                        for (int e = 0; e < MR * NR; e += 4) vst1q_s32(ac + e, vaddq_s32(vld1q_s32(ac + e), vld1q_s32(t + e)));
                    }
                }
            }
        }
        if (!(k3_neon_gemm_cfg & 1))
            for (int64_t mp = mp0; mp < mp1; mp++)
                for (int64_t np = np0; np < np1; np++) epilogue(c, acc + ((mp - mp0) * nn + (np - np0)) * MR * NR, mp * MR, np * NR);
    }
    free(acc);
}

static void gemm_run(mbpi_graph *g, mbpi_op *op)
{
    gemm_t *G = op->prep.wpack;
    gemm_run_t c = {g, op, G, IN(0), NULL, {NULL}, {0}, NULL, 0, P(0), 0, 0, 0, 0, 0, 0};
    const int64_t M = c.M;
    if (M <= 0) return;
    if (G->qop >= 0) {
        if (G->rsqcap < M) { free(G->rsq); G->rsqcap = M; G->rsq = amalloc((size_t)M * 4); }
        c.rs = G->rsq;
    } else if (DT(op->in[1]) == DT_F16) {
        if (G->rscap < M) { free(G->rs32); G->rscap = M; G->rs32 = amalloc((size_t)M * 4); }
        widen(G->rs32, IN(1), 1, M);
        c.rs = G->rs32;
    } else c.rs = IN(1);
    for (int j = 0; j < op->nout && j < 3; j++) { c.out[j] = OUT(j); c.oh[j] = DT(op->out[j]) == DT_F16; }
    if (op->kind == K_LINEAR_DQ_ADD_S8) { c.add = IN(2); c.addh = DT(op->in[2]) == DT_F16; }
    c.mP = rup(M, MR) / MR;
    c.nP = G->Np / NR;
    if (G->apcap < c.mP * MR * G->Kp) {
        free(G->ap);
        G->apcap = c.mP * MR * G->Kp;
        G->ap = amalloc((size_t)G->apcap);
    }
    const int nw = mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : mbpi_pool_size();
    if (k3_neon_gemm_cfg & 2) {}
    else if (G->qop >= 0) par(c.mP, M * G->Kp * 16, fqpack_range, &c, 1);
    else par(c.mP, M * G->Kp * 4, apack_range, &c, 1);
    /* units: n chunks of panels that stay in L2 (<= 160 KB of weights), m chunks of up to 8 panels; at least 3 units
     * per worker when the shape allows */
    const int64_t kbytes = k3_neon_kc > 0 && G->Kp > 2 * k3_neon_kc ? k3_neon_kc : G->Kp;
    int64_t ncp = k3_neon_nc > 0 ? k3_neon_nc : 163840 / (NR * kbytes);
    if (ncp < 1) ncp = 1;
    if (ncp > c.nP) ncp = c.nP;
    int64_t mcp = k3_neon_mc > 0 ? k3_neon_mc : 8;
    if (mcp > c.mP) mcp = c.mP;
    if (!k3_neon_mc)
        while (mcp > 1 && ((c.mP + mcp - 1) / mcp) * ((c.nP + ncp - 1) / ncp) < 3 * nw) mcp--;
    if (!k3_neon_nc)
        while (ncp > 1 && ((c.mP + mcp - 1) / mcp) * ((c.nP + ncp - 1) / ncp) < 3 * nw) ncp = (ncp + 1) / 2;
    c.mcp = mcp;
    c.ncp = ncp;
    c.nmu = (c.mP + mcp - 1) / mcp;
    c.nnu = (c.nP + ncp - 1) / ncp;
    par(c.nmu * c.nnu, M * G->N * G->Kp, gemm_range, &c, 1);
}

/* ================================================================================= quantize_rows_s8 ========== */
static void quant_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t K = P(1);
    const int xh = DT(op->in[0]) == DT_F16, sh = DT(op->out[1]) == DT_F16;
    const uint8_t *X = IN(0);
    float *ci = c->x ? NULL : amalloc((size_t)K * 4), *v = amalloc((size_t)K * 4 + 64);
    if (ci) widen(ci, IN(1), DT(op->in[1]) == DT_F16, K);
    int8_t *Y = OUT(0);
    for (int64_t m = m0; m < m1; m++) stx1(OUT(1), sh, m, q_row(X + m * K * (xh ? 2 : 4), xh, ci, K, v, Y + m * K));
    free(ci); free(v);
}

/* ========================================================================================== im2col ============ */
static void im2col_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8), PH = P(9),
                  PW = P(10), DH = P(11), DW = P(12), KK = IC * KH * KW;
    const size_t es = mbpi_esz(DT(op->in[0]));
    const uint8_t *x = IN(0);
    uint8_t *y = OUT(0);
    for (int64_t r = r0; r < r1; r++) {
        const int64_t oh = r / OW, ow = r % OW;
        uint8_t *d = y + r * KK * es;
        if (P(13) == 1) {
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = ow * SW - PW + kw * DW;
                    if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + (ih * IW + iw) * IC * es, IC * es);
                    else memset(d, 0, IC * es);
                    d += IC * es;
                }
            }
        } else {
            for (int64_t ic = 0; ic < IC; ic++)
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    for (int64_t kw = 0; kw < KW; kw++) {
                        const int64_t iw = ow * SW - PW + kw * DW;
                        if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + ((ic * IH + ih) * IW + iw) * es, es);
                        else memset(d, 0, es);
                        d += es;
                    }
                }
        }
    }
}

/* ===================================================================================== elementwise =========== */
/* binary16 unary tables: T[h] = f16(ref(f32(h))) with the reference's scalar code: exact by construction */
typedef struct lut { int kind, opc; float p0, p1; uint16_t *t; struct lut *next; } lut_t;
static lut_t *g_luts;
static pthread_mutex_t g_lut_mu = PTHREAD_MUTEX_INITIALIZER;
static float ref_unary(int kind, int opc, float x, float p0, float p1)
{
    switch (kind) {
    case K_SIGMOID: return 1.0f / (1.0f + expf(-x));
    case K_SILU: return x / (1.0f + expf(-x));
    case K_GELU: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
    case K_GELU_EXACT: return 0.5f * x * (1.0f + tanhf(0.79788456080286536f * (x + 0.044715f * x * x * x)));
    case K_TANH: return tanhf(x);
    case K_SOFTPLUS: return x > 20.0f ? x : log1pf(expf(x));
    case K_RELU: return x > 0 ? x : 0.0f;
    case K_EWISE1:
        switch (opc) {
        case 0: return -x;
        case 1: return expf(x);
        case 2: return logf(x);
        case 3: return sqrtf(x);
        case 4: return 1.0f / sqrtf(x);
        case 5: return fabsf(x);
        case 6: return tanhf(x);
        case 7: return 1.0f / (1.0f + expf(-x));
        case 8: return x > 0 ? x : 0.0f;
        case 9: return sinf(x);
        case 10: return cosf(x);
        case 11: return erff(x);
        case 12: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
        case 13: return 0.5f * x * (1.0f + tanhf(0.79788456080286536f * (x + 0.044715f * x * x * x)));
        case 14: return x / (1.0f + expf(-x));
        case 15: return x < p0 ? p0 : (x > p1 ? p1 : x);
        case 16: return 1.0f / x;
        case 17: return x * x;
        case 19: return x > 0 ? x : x * p0;
        case 20: return x > 0 ? x : p0 * (expf(x) - 1.0f);
        case 30: return x;
        default: return NAN;
        }
    }
    return NAN;
}
static int ew1_known(int opc) { return (opc >= 0 && opc <= 17 && opc != 18) || opc == 19 || opc == 20 || opc == 30; }
static const uint16_t *lut_get(int kind, int opc, float p0, float p1)
{
    pthread_mutex_lock(&g_lut_mu);
    lut_t *l = g_luts;
    for (; l; l = l->next)
        if (l->kind == kind && l->opc == opc && l->p0 == p0 && l->p1 == p1) break;
    if (!l) {
        l = calloc(1, sizeof *l);
        l->kind = kind; l->opc = opc; l->p0 = p0; l->p1 = p1;
        l->t = amalloc(65536 * 2);
        for (int h = 0; h < 65536; h++) l->t[h] = f2h(ref_unary(kind, opc, h2f((uint16_t)h), p0, p1));
        l->next = g_luts;
        g_luts = l;
    }
    pthread_mutex_unlock(&g_lut_mu);
    return l->t;
}

static void lut_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const uint16_t *x = IN(0), *T = c->x;
    uint16_t *y = OUT(0);
    int64_t i = i0;
    for (; i + 4 <= i1; i += 4) {
        const uint16_t a = x[i], b = x[i + 1], d = x[i + 2], e = x[i + 3];
        y[i] = T[a]; y[i + 1] = T[b]; y[i + 2] = T[d]; y[i + 3] = T[e];
    }
    for (; i < i1; i++) y[i] = T[x[i]];
}

/* fp32-storage unary transcendental ops: the reference's scalar libm, in parallel (exact) */
static void unary32_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const float *x = IN(0);
    float *y = OUT(0);
    const int opc = op->kind == K_EWISE1 ? (int)P(0) : -1;
    for (int64_t i = i0; i < i1; i++) y[i] = ref_unary(op->kind, opc, x[i], (float)op->fp[0], (float)op->fp[1]);
}

/* simple exact vector ops on fp32 / binary16 tensors (contiguous): relu, add, mul, mul_scalar, ewise_scalar */
static inline float32x4_t ews_vec(int opc, float32x4_t x, float32x4_t c)
{
    switch (opc) {
    case 0: return vaddq_f32(x, c);
    case 1: return vsubq_f32(x, c);
    case 2: return vsubq_f32(c, x);
    case 3: return vmulq_f32(x, c);
    case 4: return vdivq_f32(x, c);
    case 5: return vdivq_f32(c, x);
    case 8: return vbslq_f32(vcltq_f32(x, c), c, x);     /* x < c ? c : x */
    default: return vbslq_f32(vcgtq_f32(x, c), c, x);    /* 9: x > c ? c : x */
    }
}
static void vec_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const void *a = IN(0), *b = op->nin > 1 ? IN(1) : NULL;
    void *y = OUT(0);
    const int ah = DT(op->in[0]) == DT_F16, bh = b && DT(op->in[1]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const int kind = op->kind, opc = kind == K_EWISE_SCALAR ? (int)P(0) : 0;
    const float32x4_t cs = vdupq_n_f32((float)op->fp[0]), z = vdupq_n_f32(0.0f);
    int64_t i = i0;
    for (; i + 4 <= i1; i += 4) {
        const float32x4_t x = ldx4(a, ah, i);
        float32x4_t r;
        switch (kind) {
        case K_RELU: r = vbslq_f32(vcgtq_f32(x, z), x, z); break;
        case K_ADD: r = vaddq_f32(x, ldx4(b, bh, i)); break;
        case K_MUL: r = vmulq_f32(x, ldx4(b, bh, i)); break;
        case K_MUL_SCALAR: r = vmulq_f32(x, cs); break;
        default: r = ews_vec(opc, x, cs); break;
        }
        stx4(y, yh, i, r);
    }
    for (; i < i1; i++) {
        const float x = ldx1(a, ah, i), cc = (float)op->fp[0];
        float r;
        switch (kind) {
        case K_RELU: r = x > 0 ? x : 0.0f; break;
        case K_ADD: r = x + ldx1(b, bh, i); break;
        case K_MUL: r = x * ldx1(b, bh, i); break;
        case K_MUL_SCALAR: r = x * cc; break;
        default:
            switch (opc) {
            case 0: r = x + cc; break;
            case 1: r = x - cc; break;
            case 2: r = cc - x; break;
            case 3: r = x * cc; break;
            case 4: r = x / cc; break;
            case 5: r = cc / x; break;
            case 8: r = x < cc ? cc : x; break;
            default: r = x > cc ? cc : x; break;
            }
        }
        stx1(y, yh, i, r);
    }
}

/* ewise2 with 6-D broadcast strides; exact for opc 0-5 (one fp32 op, alpha handled as in the reference) */
static void ew2_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const void *a = IN(0), *b = IN(1);
    void *y = OUT(0);
    const int ah = DT(op->in[0]) == DT_F16, bh = DT(op->in[1]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const int64_t *d = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
    const int opc = (int)P(0);
    const float al = (float)op->fp[0];
    const float32x4_t va = vdupq_n_f32(al);
    for (int64_t r = r0; r < r1; r++) {     /* r indexes (i0..i4) */
        int64_t q = r, ix[5];
        for (int j = 4; j >= 0; j--) { ix[j] = q % d[j]; q /= d[j]; }
        int64_t pa = 0, pb = 0;
        for (int j = 0; j < 5; j++) { pa += ix[j] * sa[j]; pb += ix[j] * sb[j]; }
        const int64_t o = r * d[5];
        int64_t i = 0;
        if (sa[5] == 1 && (sb[5] == 1 || sb[5] == 0)) {
            for (; i + 4 <= d[5]; i += 4) {
                const float32x4_t x = ldx4(a, ah, pa + i);
                const float32x4_t w = sb[5] ? ldx4(b, bh, pb + i) : vdupq_n_f32(ldx1(b, bh, pb));
                float32x4_t v;
                switch (opc) {
                case 0: v = al == 1.0f ? vaddq_f32(x, w) : vaddq_f32(x, vmulq_f32(va, w)); break;
                case 1: v = al == 1.0f ? vsubq_f32(x, w) : vsubq_f32(x, vmulq_f32(va, w)); break;
                case 2: v = vmulq_f32(x, w); break;
                case 3: v = vdivq_f32(x, w); break;
                case 4: v = vbslq_f32(vcgtq_f32(x, w), x, w); break;
                default: v = vbslq_f32(vcltq_f32(x, w), x, w); break;
                }
                stx4(y, yh, o + i, v);
            }
        }
        for (; i < d[5]; i++) {
            const float x = ldx1(a, ah, pa + i * sa[5]), w = ldx1(b, bh, pb + i * sb[5]);
            float v;
            switch (opc) {
            case 0: v = al == 1.0f ? x + w : x + al * w; break;
            case 1: v = al == 1.0f ? x - w : x - al * w; break;
            case 2: v = x * w; break;
            case 3: v = x / w; break;
            case 4: v = x > w ? x : w; break;
            case 5: v = x < w ? x : w; break;
            default: v = powf(x, w); break;
            }
            stx1(y, yh, o + i, v);
        }
    }
}

static void cast_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int ah = DT(op->in[0]) == DT_F16;
    const void *a = IN(0);
    void *b = OUT(0);
    if (DT(op->in[0]) == DT(op->out[0])) {
        const size_t es = mbpi_esz(DT(op->in[0]));
        memcpy((uint8_t *)b + i0 * es, (const uint8_t *)a + i0 * es, (size_t)(i1 - i0) * es);
        return;
    }
    if (ah) widen((float *)b + i0, (const uint16_t *)a + i0, 1, i1 - i0);
    else k3_f16_convert((const float *)a + i0, (uint16_t *)b + i0, i1 - i0, 1);
}

/* strided_copy: 6-D box, parallel over the outer five dimensions */
static void scopy_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const size_t es = mbpi_esz(DT(op->in[0]));
    const int64_t off = op->ip[0], *d = op->ip + 1, *s = op->ip + 7;
    const uint8_t *in = IN(0);
    uint8_t *out = OUT(0);
    for (int64_t r = r0; r < r1; r++) {
        int64_t q = r, ix[5];
        for (int j = 4; j >= 0; j--) { ix[j] = q % d[j]; q /= d[j]; }
        int64_t b = off;
        for (int j = 0; j < 5; j++) b += ix[j] * s[j];
        uint8_t *o = out + r * d[5] * es;
        if (s[5] == 1) memcpy(o, in + b * es, d[5] * es);
        else if (es == 2) { const uint16_t *p = (const uint16_t *)in + b; uint16_t *oo = (uint16_t *)o; for (int64_t i = 0; i < d[5]; i++) oo[i] = p[i * s[5]]; }
        else if (es == 4) { const uint32_t *p = (const uint32_t *)in + b; uint32_t *oo = (uint32_t *)o; for (int64_t i = 0; i < d[5]; i++) oo[i] = p[i * s[5]]; }
        else for (int64_t i = 0; i < d[5]; i++) memcpy(o + i * es, in + (b + i * s[5]) * es, es);
    }
}

/* ================================================================================ vector expf (non-exact) ===== */
/* exp(x) = 2^n * p(r), r = x - n ln2 in [-ln2/2, ln2/2], degree-6 polynomial: max rel. error ~1.5e-7 (about 1-2 ulp) */
static inline float32x4_t vexpq(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.7f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}

/* ======================================================================================== row ops ============ */
static void softmax_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t K = P(1);
    const int xh = DT(op->in[0]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const void *X = IN(0);
    void *Y = OUT(0);
    float *b = amalloc((size_t)K * 4 + 64);
    for (int64_t m = m0; m < m1; m++) {
        const int64_t o = m * K;
        float32x4_t mx = vdupq_n_f32(-INFINITY);
        int64_t k = 0;
        for (; k + 4 <= K; k += 4) mx = vmaxq_f32(mx, ldx4(X, xh, o + k));
        float mxs = vmaxvq_f32(mx);
        for (; k < K; k++) { const float v = ldx1(X, xh, o + k); mxs = v > mxs ? v : mxs; }
        const float32x4_t vm = vdupq_n_f32(mxs);
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
        for (k = 0; k + 8 <= K; k += 8) {
            const float32x4_t e0 = vexpq(vsubq_f32(ldx4(X, xh, o + k), vm)), e1 = vexpq(vsubq_f32(ldx4(X, xh, o + k + 4), vm));
            vst1q_f32(b + k, e0); vst1q_f32(b + k + 4, e1);
            s0 = vaddq_f32(s0, e0); s1 = vaddq_f32(s1, e1);
        }
        float ss = vaddvq_f32(vaddq_f32(s0, s1));
        for (; k < K; k++) { b[k] = expf(ldx1(X, xh, o + k) - mxs); ss += b[k]; }
        const float inv = 1.0f / ss;
        const float32x4_t vs = vdupq_n_f32(inv);
        for (k = 0; k + 4 <= K; k += 4) stx4(Y, yh, o + k, vmulq_f32(vld1q_f32(b + k), vs));
        for (; k < K; k++) stx1(Y, yh, o + k, b[k] * inv);
    }
    free(b);
}

static void norm_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t K = P(1);
    const int xh = DT(op->in[0]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const void *X = IN(0);
    void *Y = OUT(0);
    const float eps = (float)op->fp[0];
    const float *ga = op->kind == K_LAYER_NORM ? wf(op, 0) : NULL, *be = op->kind == K_LAYER_NORM ? wf(op, 1) : NULL;
    float sb[2048 + 16] __attribute__((aligned(16)));
    const int onstack = c->x == (void *)1 && K <= 2048;   /* hlin_fuse marked this norm (--neon-h16 graphs) */
    float *b = onstack ? sb : amalloc((size_t)K * 4 + 64);
    for (int64_t m = m0; m < m1; m++) {
        widen(b, (const uint8_t *)X + m * K * (xh ? 2 : 4), xh, K);
        if (op->kind == K_LAYER_NORM) {
            float64x2_t s0 = vdupq_n_f64(0), s1 = s0;
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t v = vld1q_f32(b + k);
                s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(v)));
                s1 = vaddq_f64(s1, vcvt_high_f64_f32(v));
            }
            double s = vaddvq_f64(vaddq_f64(s0, s1));
            for (; k < K; k++) s += b[k];
            const float mean = (float)(s / K);
            const float32x4_t vm = vdupq_n_f32(mean);
            float64x2_t v0 = vdupq_n_f64(0), v1 = v0;
            for (k = 0; k + 4 <= K; k += 4) {
                const float32x4_t dd = vsubq_f32(vld1q_f32(b + k), vm);
                const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(dd)), d1 = vcvt_high_f64_f32(dd);
                v0 = vaddq_f64(v0, vmulq_f64(d0, d0));
                v1 = vaddq_f64(v1, vmulq_f64(d1, d1));
            }
            double v = vaddvq_f64(vaddq_f64(v0, v1));
            for (; k < K; k++) v += (double)(b[k] - mean) * (b[k] - mean);
            const float rstd = 1.0f / sqrtf((float)(v / K) + eps);
            const float32x4_t vr = vdupq_n_f32(rstd);
            for (k = 0; k + 4 <= K; k += 4) {
                float32x4_t t = vmulq_f32(vsubq_f32(vld1q_f32(b + k), vm), vr);
                if (ga) t = vmulq_f32(t, vld1q_f32(ga + k));
                t = vaddq_f32(t, be ? vld1q_f32(be + k) : vdupq_n_f32(0.0f));
                stx4(Y, yh, m * K + k, t);
            }
            for (; k < K; k++) {
                const float t = (b[k] - mean) * rstd;
                stx1(Y, yh, m * K + k, (ga ? t * ga[k] : t) + (be ? be[k] : 0.0f));
            }
        } else {                                  /* rms_norm: vector sum (order differs from the reference) */
            float32x4_t s = vdupq_n_f32(0);
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) { const float32x4_t v = vld1q_f32(b + k); s = vaddq_f32(s, vmulq_f32(v, v)); }
            float ss = vaddvq_f32(s);
            for (; k < K; k++) ss += b[k] * b[k];
            const float dd = sqrtf(ss / (float)K + eps);
            const float32x4_t vd = vdupq_n_f32(dd);
            for (k = 0; k + 4 <= K; k += 4) stx4(Y, yh, m * K + k, vdivq_f32(vld1q_f32(b + k), vd));
            for (; k < K; k++) stx1(Y, yh, m * K + k, b[k] / dd);
        }
    }
    if (!onstack) free(b);
}

/* rope_half (exact: same fp32 ops) */
static void rope_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t H = P(1), half = P(2);
    const void *X = IN(0), *C = IN(1), *S = IN(2);
    void *Y = OUT(0);
    const int xh = DT(op->in[0]) == DT_F16, chh = DT(op->in[1]) == DT_F16, shh = DT(op->in[2]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t h = 0; h < H; h++) {
            const int64_t xo = (r * H + h) * 2 * half;
            int64_t j = 0;
            for (; j + 4 <= half; j += 4) {
                const float32x4_t cc = ldx4(C, chh, r * half + j), ss = ldx4(S, shh, r * half + j);
                const float32x4_t x0 = ldx4(X, xh, xo + j), x1 = ldx4(X, xh, xo + half + j);
                stx4(Y, yh, xo + j, vsubq_f32(vmulq_f32(x0, cc), vmulq_f32(x1, ss)));
                stx4(Y, yh, xo + half + j, vaddq_f32(vmulq_f32(x1, cc), vmulq_f32(x0, ss)));
            }
            for (; j < half; j++) {
                const float cc = ldx1(C, chh, r * half + j), ss = ldx1(S, shh, r * half + j);
                const float x0 = ldx1(X, xh, xo + j), x1 = ldx1(X, xh, xo + half + j);
                const float a = x0 * cc, b = x1 * ss, d = x1 * cc, e = x0 * ss;
                stx1(Y, yh, xo + j, a - b);
                stx1(Y, yh, xo + half + j, d + e);
            }
        }
}

/* silu_mul: x / (1 + exp(-x)) * b with the vector exp (non-exact) */
static void silumul_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const void *A = IN(0), *B = IN(1);
    void *Y = OUT(0);
    const int ah = DT(op->in[0]) == DT_F16, bh = DT(op->in[1]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const float32x4_t one = vdupq_n_f32(1.0f);
    int64_t i = i0;
    for (; i + 4 <= i1; i += 4) {
        const float32x4_t x = ldx4(A, ah, i);
        const float32x4_t s = vdivq_f32(x, vaddq_f32(one, vexpq(vnegq_f32(x))));
        stx4(Y, yh, i, vmulq_f32(s, ldx4(B, bh, i)));
    }
    for (; i < i1; i++) { const float x = ldx1(A, ah, i); stx1(Y, yh, i, x / (1.0f + expf(-x)) * ldx1(B, bh, i)); }
}

/* maxpool2d, NHWC (P(14) == 1) vectorised over channels; exact */
static void maxpool_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t C = P(0) * P(1), IH = P(2), IW = P(3), OW = P(5), KH = P(6), KW = P(7), SH = P(8), SW = P(9),
                  PH = P(10), PW = P(11), DH = P(12), DW = P(13);
    const void *X = IN(0);
    void *Y = OUT(0);
    const int xh = DT(op->in[0]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    float *acc = amalloc((size_t)C * 4 + 64);
    for (int64_t r = r0; r < r1; r++) {
        const int64_t oh = r / OW, ow = r % OW;
        for (int64_t cc = 0; cc < C; cc++) acc[cc] = -INFINITY;
        for (int64_t kh = 0; kh < KH; kh++) {
            const int64_t ih = oh * SH - PH + kh * DH;
            if (ih < 0 || ih >= IH) continue;
            for (int64_t kw = 0; kw < KW; kw++) {
                const int64_t iw = ow * SW - PW + kw * DW;
                if (iw < 0 || iw >= IW) continue;
                const int64_t o = (ih * IW + iw) * C;
                int64_t cc = 0;
                for (; cc + 4 <= C; cc += 4) {
                    const float32x4_t v = ldx4(X, xh, o + cc), m = vld1q_f32(acc + cc);
                    vst1q_f32(acc + cc, vbslq_f32(vcgtq_f32(v, m), v, m));
                }
                for (; cc < C; cc++) { const float v = ldx1(X, xh, o + cc); acc[cc] = v > acc[cc] ? v : acc[cc]; }
            }
        }
        for (int64_t cc = 0; cc < C; cc++) stx1(Y, yh, r * C + cc, acc[cc]);
    }
    free(acc);
}

/* ======================================================================== fp32 GEMM (bmm, matmul, conv, sdpa) == */
/* C(m, n) = sum_k A(m, k) B(k, n), operands addressed by element strides in fp32 or binary16 tensors; packed per call
 * into fp32 panels (A: 8 rows [k][8], B: 12 columns [k][12]); micro-kernel 8 x 12 with FMLA by element. */
typedef struct {
    const void *a; int ah; int64_t ams, aks;
    const void *b; int bh; int64_t bks, bns;
    void *c; int ch; int64_t cms, cns;
    int64_t M, N, K;
    const float *bias_n;       /* per column bias (or NULL) */
    const float *bias_m;       /* per row bias (or NULL) */
    float alpha;               /* scale of the product */
} sg_t;

static void sk_8x12(const float *a, const float *b, int64_t K, float *c)
{
    float32x4_t c00 = vdupq_n_f32(0), c01 = c00, c02 = c00, c10 = c00, c11 = c00, c12 = c00, c20 = c00, c21 = c00,
                c22 = c00, c30 = c00, c31 = c00, c32 = c00, c40 = c00, c41 = c00, c42 = c00, c50 = c00, c51 = c00,
                c52 = c00, c60 = c00, c61 = c00, c62 = c00, c70 = c00, c71 = c00, c72 = c00;
    for (int64_t k = 0; k < K; k++) {
        const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4);
        const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8);
        c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0); c02 = vfmaq_laneq_f32(c02, b2, a0, 0);
        c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1); c12 = vfmaq_laneq_f32(c12, b2, a0, 1);
        c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2); c22 = vfmaq_laneq_f32(c22, b2, a0, 2);
        c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3); c32 = vfmaq_laneq_f32(c32, b2, a0, 3);
        c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0); c42 = vfmaq_laneq_f32(c42, b2, a1, 0);
        c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1); c52 = vfmaq_laneq_f32(c52, b2, a1, 1);
        c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2); c62 = vfmaq_laneq_f32(c62, b2, a1, 2);
        c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3); c72 = vfmaq_laneq_f32(c72, b2, a1, 3);
        a += 8;
        b += 12;
    }
    vst1q_f32(c + 0, c00); vst1q_f32(c + 4, c01); vst1q_f32(c + 8, c02);
    vst1q_f32(c + 12, c10); vst1q_f32(c + 16, c11); vst1q_f32(c + 20, c12);
    vst1q_f32(c + 24, c20); vst1q_f32(c + 28, c21); vst1q_f32(c + 32, c22);
    vst1q_f32(c + 36, c30); vst1q_f32(c + 40, c31); vst1q_f32(c + 44, c32);
    vst1q_f32(c + 48, c40); vst1q_f32(c + 52, c41); vst1q_f32(c + 56, c42);
    vst1q_f32(c + 60, c50); vst1q_f32(c + 64, c51); vst1q_f32(c + 68, c52);
    vst1q_f32(c + 72, c60); vst1q_f32(c + 76, c61); vst1q_f32(c + 80, c62);
    vst1q_f32(c + 84, c70); vst1q_f32(c + 88, c71); vst1q_f32(c + 92, c72);
}

static inline void tr4(float32x4_t *v)      /* in-place 4 x 4 transpose */
{
    const float32x4_t a0 = vtrn1q_f32(v[0], v[1]), a1 = vtrn2q_f32(v[0], v[1]), a2 = vtrn1q_f32(v[2], v[3]), a3 = vtrn2q_f32(v[2], v[3]);
    v[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(a0), vreinterpretq_f64_f32(a2)));
    v[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(a0), vreinterpretq_f64_f32(a2)));
    v[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(a1), vreinterpretq_f64_f32(a3)));
    v[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(a1), vreinterpretq_f64_f32(a3)));
}
/* d[k * W + c] = X(c, k) for c < W (W = 8 or 12 lines; line c at element offset off[c], k contiguous); lines >= nl are 0 */
static void pack_lines(const void *x, int xh, const int64_t *off, int nl, int W, int64_t K, float *d)
{
    int64_t k = 0;
    for (; k + 4 <= K; k += 4)
        for (int c0 = 0; c0 < W; c0 += 4) {
            float32x4_t v[4];
            for (int j = 0; j < 4; j++) v[j] = c0 + j < nl ? ldx4(x, xh, off[c0 + j] + k) : vdupq_n_f32(0.0f);
            tr4(v);
            for (int j = 0; j < 4; j++) vst1q_f32(d + (k + j) * W + c0, v[j]);
        }
    for (; k < K; k++)
        for (int c = 0; c < W; c++) d[k * W + c] = c < nl ? ldx1(x, xh, off[c] + k) : 0.0f;
}
static void sg_packA(const sg_t *s, int64_t m0, float *d)
{
    const int nl = s->M - m0 < MR ? (int)(s->M - m0) : MR;
    if (s->aks == 1) {
        int64_t off[MR];
        for (int r = 0; r < MR; r++) off[r] = (m0 + r) * s->ams;
        pack_lines(s->a, s->ah, off, nl, MR, s->K, d);
        return;
    }
    if (s->ams == 1 && nl == MR) {
        for (int64_t k = 0; k < s->K; k++) {
            vst1q_f32(d + k * MR, ldx4(s->a, s->ah, m0 + k * s->aks));
            vst1q_f32(d + k * MR + 4, ldx4(s->a, s->ah, m0 + 4 + k * s->aks));
        }
        return;
    }
    for (int64_t k = 0; k < s->K; k++)
        for (int r = 0; r < MR; r++) {
            const int64_t m = m0 + r;
            d[k * MR + r] = m < s->M ? ldx1(s->a, s->ah, m * s->ams + k * s->aks) : 0.0f;
        }
}
static void sg_packB(const sg_t *s, int64_t n0, float *d)
{
    const int64_t nr = s->N - n0 < NR ? s->N - n0 : NR;
    if (s->bks == 1) {
        int64_t off[NR];
        for (int c = 0; c < NR; c++) off[c] = (n0 + c) * s->bns;
        pack_lines(s->b, s->bh, off, (int)nr, NR, s->K, d);
        return;
    }
    if (s->bns == 1 && nr == NR) {
        for (int64_t k = 0; k < s->K; k++) {
            const int64_t o = k * s->bks + n0;
            vst1q_f32(d + k * NR, ldx4(s->b, s->bh, o));
            vst1q_f32(d + k * NR + 4, ldx4(s->b, s->bh, o + 4));
            vst1q_f32(d + k * NR + 8, ldx4(s->b, s->bh, o + 8));
        }
        return;
    }
    for (int64_t k = 0; k < s->K; k++)
        for (int c = 0; c < NR; c++) d[k * NR + c] = c < nr ? ldx1(s->b, s->bh, k * s->bks + (n0 + c) * s->bns) : 0.0f;
}
static void sg_store(const sg_t *s, const float *t, int64_t m0, int64_t n0)
{
    const int64_t mr = s->M - m0 < MR ? s->M - m0 : MR, nr = s->N - n0 < NR ? s->N - n0 : NR;
    if (s->cns == 1 && nr == NR) {
        const float32x4_t al = vdupq_n_f32(s->alpha);
        for (int64_t r = 0; r < mr; r++) {
            const int64_t o = (m0 + r) * s->cms + n0;
            for (int j = 0; j < NR; j += 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(t + r * NR + j), al);
                if (s->bias_n) v = vaddq_f32(v, vld1q_f32(s->bias_n + n0 + j));
                if (s->bias_m) v = vaddq_f32(v, vdupq_n_f32(s->bias_m[m0 + r]));
                stx4(s->c, s->ch, o + j, v);
            }
        }
        return;
    }
    for (int64_t r = 0; r < mr; r++)
        for (int64_t j = 0; j < nr; j++) {
            float v = t[r * NR + j] * s->alpha;
            if (s->bias_n) v += s->bias_n[n0 + j];
            if (s->bias_m) v += s->bias_m[m0 + r];
            stx1(s->c, s->ch, (m0 + r) * s->cms + (n0 + j) * s->cns, v);
        }
}
static void sk_8x12_a55(const float *a, const float *b, int64_t nk4, float *c);
static inline void sk_f32(const float *a, const float *b, int64_t K, float *c)
{
    if (use_a55()) sk_8x12_a55(a, b, K, c); else sk_8x12(a, b, K, c);
}
/* whole GEMM on the calling thread (bpack: K x Np floats; apack: K x 8) */
static void sgemm_serial(const sg_t *s, float *apack, float *bpack)
{
    const int64_t Np = rup(s->N, NR);
    float t[MR * NR] __attribute__((aligned(64)));
    for (int64_t n0 = 0; n0 < Np; n0 += NR) sg_packB(s, n0, bpack + n0 * s->K);
    for (int64_t m0 = 0; m0 < s->M; m0 += MR) {
        sg_packA(s, m0, apack);
        for (int64_t n0 = 0; n0 < Np; n0 += NR) {
            sk_f32(apack, bpack + n0 * s->K, s->K, t);
            sg_store(s, t, m0, n0);
        }
    }
}

/* parallel GEMM: B packed once, m panels over the pool */
typedef struct { const sg_t *s; float *bpack; } sgp_t;
static void sgB_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    sgp_t *c = vc;
    for (int64_t p = p0; p < p1; p++) sg_packB(c->s, p * NR, c->bpack + p * NR * c->s->K);
}
static void sgM_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    sgp_t *c = vc;
    const sg_t *s = c->s;
    const int64_t Np = rup(s->N, NR);
    float *ap = amalloc((size_t)s->K * MR * 4);
    float t[MR * NR] __attribute__((aligned(64)));
    for (int64_t p = p0; p < p1; p++) {
        sg_packA(s, p * MR, ap);
        for (int64_t n0 = 0; n0 < Np; n0 += NR) {
            sk_f32(ap, c->bpack + n0 * s->K, s->K, t);
            sg_store(s, t, p * MR, n0);
        }
    }
    free(ap);
}
static void sgemm_par(const sg_t *s)
{
    const int64_t Np = rup(s->N, NR);
    sgp_t c = {s, amalloc((size_t)(Np * s->K) * 4)};
    par(Np / NR, s->K * Np, sgB_range, &c, 1);
    par(rup(s->M, MR) / MR, s->M * s->N * s->K, sgM_range, &c, 1);
    free(c.bpack);
}

/* bmm_strided: batches over the pool when there are enough of them, else one parallel GEMM per batch */
typedef struct { mbpi_graph *g; mbpi_op *op; } bmmc_t;
static void bmm_one(mbpi_graph *g, mbpi_op *op, int64_t x, int64_t y, int serial, float *ap, float *bp)
{
    const int64_t *p = op->ip;
    sg_t s = {0};
    s.a = IN(0); s.ah = DT(op->in[0]) == DT_F16; s.b = IN(1); s.bh = DT(op->in[1]) == DT_F16;
    s.c = OUT(0); s.ch = DT(op->out[0]) == DT_F16;
    s.M = p[2]; s.K = p[3]; s.N = p[4];
    const int64_t aoff = p[5] + x * p[6] + y * p[7], boff = p[10] + x * p[11] + y * p[12], coff = p[15] + x * p[16] + y * p[17];
    s.a = (const uint8_t *)s.a + aoff * (s.ah ? 2 : 4); s.ams = p[8]; s.aks = p[9];
    s.b = (const uint8_t *)s.b + boff * (s.bh ? 2 : 4); s.bks = p[13]; s.bns = p[14];
    s.c = (uint8_t *)s.c + coff * (s.ch ? 2 : 4); s.cms = p[18]; s.cns = p[19];
    s.alpha = 1.0f;
    if (serial) sgemm_serial(&s, ap, bp); else sgemm_par(&s);
}
static void bmm_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    bmmc_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t B1 = P(1), K = P(3), N = P(4);
    float *ap = amalloc((size_t)K * MR * 4), *bp = amalloc((size_t)K * rup(N, NR) * 4);
    for (int64_t b = b0; b < b1; b++) bmm_one(g, op, b / B1, b % B1, 1, ap, bp);
    free(ap);
    free(bp);
}
static void bmm_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t B0 = P(0), B1 = P(1), M = P(2), K = P(3), N = P(4);
    /* zero the output first (the reference memsets p[20] elements: strided outputs may leave gaps) */
    memset(OUT(0), 0, (size_t)P(20) * mbpi_esz(DT(op->out[0])));
    const int nw = mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : mbpi_pool_size();
    bmmc_t c = {g, op};
    if (B0 * B1 >= 2 * nw || M < 4 * MR) par(B0 * B1, B0 * B1 * M * N * K, bmm_range, &c, 1);
    else
        for (int64_t x = 0; x < B0; x++)
            for (int64_t y = 0; y < B1; y++) bmm_one(g, op, x, y, 0, NULL, NULL);
}

static void matmul_run(mbpi_graph *g, mbpi_op *op)
{
    sg_t s = {0};
    s.M = P(0); s.K = P(1); s.N = P(2);
    s.a = IN(0); s.ah = DT(op->in[0]) == DT_F16; s.ams = s.K; s.aks = 1;
    s.b = IN(1); s.bh = DT(op->in[1]) == DT_F16; s.bks = s.N; s.bns = 1;
    s.c = OUT(0); s.ch = DT(op->out[0]) == DT_F16; s.cms = s.N; s.cns = 1;
    s.alpha = 1.0f;
    sgemm_par(&s);
}

/* fp32 linear (weights [N, K]) */
static void linear_run(mbpi_graph *g, mbpi_op *op)
{
    sg_t s = {0};
    s.M = P(0); s.K = P(1); s.N = P(2);
    s.a = IN(0); s.ah = DT(op->in[0]) == DT_F16; s.ams = s.K; s.aks = 1;
    s.b = wf(op, 0); s.bh = 0; s.bks = 1; s.bns = s.K;
    s.c = OUT(0); s.ch = DT(op->out[0]) == DT_F16; s.cms = s.N; s.cns = 1;
    s.bias_n = wf(op, 1);
    s.alpha = 1.0f;
    sgemm_par(&s);
}

/* conv2d (NCHW, groups 1): column matrix [IC*KH*KW, OH*OW] per image (built in parallel), then
 * C[oc, p] = W[oc, :] . col[:, p] (fp32 GEMM) */
typedef struct { mbpi_graph *g; mbpi_op *op; float *col; const void *x; } convc_t;
static void convcol_range(void *vc, int64_t l0, int64_t l1, int wid)
{
    (void)wid;
    convc_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OH = P(5), OW = P(6), KH = P(7), KW = P(8), SH = P(9), SW = P(10), PH = P(11),
                  PW = P(12), DH = P(13), DW = P(14), PP = OH * OW;
    const int xh = DT(op->in[0]) == DT_F16;
    for (int64_t l = l0; l < l1; l++) {
        const int64_t ic = l / (KH * KW), kh = (l / KW) % KH, kw = l % KW;
        float *d = c->col + l * PP;
        for (int64_t oh = 0; oh < OH; oh++) {
            const int64_t ih = oh * SH - PH + kh * DH;
            for (int64_t ow = 0; ow < OW; ow++) {
                const int64_t iw = ow * SW - PW + kw * DW;
                d[oh * OW + ow] = ih >= 0 && ih < IH && iw >= 0 && iw < IW ? ldx1(c->x, xh, (ic * IH + ih) * IW + iw) : 0.0f;
            }
        }
    }
}
static void conv_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t N = P(0), IC = P(1), IH = P(2), IW = P(3), OC = P(4), OH = P(5), OW = P(6), KH = P(7), KW = P(8);
    const int64_t KK = IC * KH * KW, PP = OH * OW;
    const int xh = DT(op->in[0]) == DT_F16;
    convc_t c = {g, op, amalloc((size_t)(KK * PP) * 4), NULL};
    for (int64_t n = 0; n < N; n++) {
        c.x = (const uint8_t *)IN(0) + n * IC * IH * IW * (xh ? 2 : 4);
        par(KK, KK * PP, convcol_range, &c, 4);
        sg_t s = {0};
        s.M = OC; s.K = KK; s.N = PP;
        s.a = wf(op, 0); s.ams = KK; s.aks = 1;
        s.b = c.col; s.bks = PP; s.bns = 1;
        s.ch = DT(op->out[0]) == DT_F16;
        s.c = (uint8_t *)OUT(0) + n * OC * PP * (s.ch ? 2 : 4); s.cms = PP; s.cns = 1;
        s.bias_m = wf(op, 1);
        s.alpha = 1.0f;
        sgemm_par(&s);
    }
    free(c.col);
}

/* conv_transpose2d, groups 1: col[(oc, kh, kw), p] = sum_ic W[ic, oc, kh, kw] x[ic, p] (fp32 GEMM), then col2im adds into
 * the bias-initialised output (parallel over output channels: no write conflicts) */
typedef struct { mbpi_graph *g; mbpi_op *op; float *col; int64_t n; } convt_t;
static void col2im_range(void *vc, int64_t o0, int64_t o1, int wid)
{
    (void)wid;
    convt_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OC = P(4), OH = P(5), OW = P(6), KH = P(7), KW = P(8), SH = P(9), SW = P(10),
                  PH = P(11), PW = P(12), DH = P(13), DW = P(14);
    const float *b = wf(op, 1);
    const int yh = DT(op->out[0]) == DT_F16;
    float *acc = amalloc((size_t)OH * OW * 4);
    for (int64_t oc = o0; oc < o1; oc++) {
        const float bv = b ? b[oc] : 0.0f;
        for (int64_t i = 0; i < OH * OW; i++) acc[i] = bv;
        for (int64_t kh = 0; kh < KH; kh++)
            for (int64_t kw = 0; kw < KW; kw++) {
                const float *src = c->col + ((oc * KH + kh) * KW + kw) * IH * IW;
                for (int64_t ih = 0; ih < IH; ih++) {
                    const int64_t oh = ih * SH - PH + kh * DH;
                    if (oh < 0 || oh >= OH) continue;
                    for (int64_t iw = 0; iw < IW; iw++) {
                        const int64_t ow = iw * SW - PW + kw * DW;
                        if (ow >= 0 && ow < OW) acc[oh * OW + ow] += src[ih * IW + iw];
                    }
                }
            }
        void *y = (uint8_t *)OUT(0) + (c->n * OC + oc) * OH * OW * (yh ? 2 : 4);
        int64_t i = 0;
        for (; i + 4 <= OH * OW; i += 4) stx4(y, yh, i, vld1q_f32(acc + i));
        for (; i < OH * OW; i++) stx1(y, yh, i, acc[i]);
    }
    free(acc);
}
/* vq-offload: kernel == stride, no padding / dilation: each output pixel gets exactly one column term, out = bias + col
 * (the same two-operand sum as col2im_range), gathered in parallel over output rows (col2im_range parallelises over
 * output channels only: CLIPSeg's last 4x4 / 4 transposed conv has one output channel) */
static void col2im_nov_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    convt_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OC = P(4), OH = P(5), OW = P(6), KH = P(7), KW = P(8);
    const float *b = wf(op, 1);
    const int yh = DT(op->out[0]) == DT_F16;
    float *row = amalloc((size_t)OW * 4 + 64);
    for (int64_t rr = r0; rr < r1; rr++) {
        const int64_t oc = rr / OH, oh = rr % OH, ih = oh / KH, kh = oh % KH;
        const float bv = b ? b[oc] : 0.0f;
        for (int64_t ow = 0; ow < OW; ow++) {
            const int64_t iw = ow / KW, kw = ow % KW;
            row[ow] = bv + c->col[((oc * KH + kh) * KW + kw) * IH * IW + ih * IW + iw];
        }
        void *y = (uint8_t *)OUT(0) + ((c->n * OC + oc) * OH + oh) * OW * (yh ? 2 : 4);
        int64_t i = 0;
        for (; i + 4 <= OW; i += 4) stx4(y, yh, i, vld1q_f32(row + i));
        for (; i < OW; i++) stx1(y, yh, i, row[i]);
    }
    free(row);
}
static void convt_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t N = P(0), IC = P(1), IH = P(2), IW = P(3), OC = P(4), KH = P(7), KW = P(8);
    const int xh = DT(op->in[0]) == DT_F16;
    const int64_t MM = OC * KH * KW, PP = IH * IW;
    convt_t c = {g, op, amalloc((size_t)(MM * PP) * 4), 0};
    for (int64_t n = 0; n < N; n++) {
        sg_t s = {0};
        s.M = MM; s.K = IC; s.N = PP;
        s.a = wf(op, 0); s.ams = 1; s.aks = MM;
        s.b = (const uint8_t *)IN(0) + n * IC * PP * (xh ? 2 : 4); s.bh = xh; s.bks = PP; s.bns = 1;
        s.c = c.col; s.cms = PP; s.cns = 1; s.alpha = 1.0f;
        sgemm_par(&s);
        c.n = n;
        if (P(7) == P(9) && P(8) == P(10) && !P(11) && !P(12) && P(13) == 1 && P(14) == 1 && P(5) == IH * KH &&
            P(6) == IW * KW && OC < 4 && !getenv("NEON_NOCONVTNOV"))    /* (OC >= 4: col2im_range over channels is faster) */
            par(OC * P(5), OC * P(5) * P(6) * 4, col2im_nov_range, &c, 8);
        else
            par(OC, OC * P(5) * P(6) * 4, col2im_range, &c, 1);
    }
    free(c.col);
}

/* sdpa: per (head, 8-row query block): S = Q K^T * scale (fp32 GEMM), softmax (vector exp), O = P V / sum */
typedef struct { mbpi_graph *g; mbpi_op *op; } sdpac_t;
static void sdpa_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    sdpac_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t S = P(1), D = P(2), nqb = (S + 31) / 32;
    const int qh = DT(op->in[0]) == DT_F16, kh = DT(op->in[1]) == DT_F16, vh = DT(op->in[2]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const float scale = 1.0f / sqrtf((float)D);
    float *sc = amalloc((size_t)32 * S * 4), *ap = amalloc((size_t)(D > S ? D : S) * MR * 4);
    float *kp = amalloc((size_t)D * rup(S, NR) * 4), *vp = amalloc((size_t)S * rup(D, NR) * 4);
    float *ob = amalloc((size_t)32 * D * 4);
    float t[MR * NR] __attribute__((aligned(64)));
    int64_t cur_b = -1;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t b = u / nqb, q0 = (u % nqb) * 32, qn = S - q0 < 32 ? S - q0 : 32;
        const uint8_t *Q = (const uint8_t *)IN(0) + b * S * D * (qh ? 2 : 4);
        const uint8_t *Kt = (const uint8_t *)IN(1) + b * S * D * (kh ? 2 : 4);
        const uint8_t *V = (const uint8_t *)IN(2) + b * S * D * (vh ? 2 : 4);
        sg_t s1 = {0};
        s1.M = qn; s1.K = D; s1.N = S;
        s1.a = Q + q0 * D * (qh ? 2 : 4); s1.ah = qh; s1.ams = D; s1.aks = 1;
        s1.b = Kt; s1.bh = kh; s1.bks = 1; s1.bns = D;
        s1.c = sc; s1.ch = 0; s1.cms = S; s1.cns = 1; s1.alpha = scale;
        sg_t s2 = {0};
        s2.M = qn; s2.K = S; s2.N = D;
        s2.a = sc; s2.ams = S; s2.aks = 1;
        s2.b = V; s2.bh = vh; s2.bks = D; s2.bns = 1;
        s2.c = ob; s2.cms = D; s2.cns = 1; s2.alpha = 1.0f;
        if (b != cur_b) {                         /* K^T and V panels once per head and thread */
            for (int64_t n0 = 0; n0 < rup(S, NR); n0 += NR) sg_packB(&s1, n0, kp + n0 * D);
            for (int64_t n0 = 0; n0 < rup(D, NR); n0 += NR) sg_packB(&s2, n0, vp + n0 * S);
            cur_b = b;
        }
        for (int64_t m0 = 0; m0 < qn; m0 += MR) {
            sg_packA(&s1, m0, ap);
            for (int64_t n0 = 0; n0 < rup(S, NR); n0 += NR) { sk_f32(ap, kp + n0 * D, D, t); sg_store(&s1, t, m0, n0); }
        }
        float sums[32];
        for (int64_t i = 0; i < qn; i++) {
            float *r = sc + i * S;
            float32x4_t mx = vdupq_n_f32(-INFINITY);
            int64_t j = 0;
            for (; j + 4 <= S; j += 4) mx = vmaxq_f32(mx, vld1q_f32(r + j));
            float m = vmaxvq_f32(mx);
            for (; j < S; j++) m = r[j] > m ? r[j] : m;
            float32x4_t vs = vdupq_n_f32(0);
            const float32x4_t vm = vdupq_n_f32(m);
            for (j = 0; j + 4 <= S; j += 4) { const float32x4_t e = vexpq(vsubq_f32(vld1q_f32(r + j), vm)); vst1q_f32(r + j, e); vs = vaddq_f32(vs, e); }
            float ss = vaddvq_f32(vs);
            for (; j < S; j++) { r[j] = expf(r[j] - m); ss += r[j]; }
            sums[i] = ss;
        }
        for (int64_t m0 = 0; m0 < qn; m0 += MR) {
            sg_packA(&s2, m0, ap);
            for (int64_t n0 = 0; n0 < rup(D, NR); n0 += NR) { sk_f32(ap, vp + n0 * S, S, t); sg_store(&s2, t, m0, n0); }
        }
        for (int64_t i = 0; i < qn; i++)
            for (int64_t d = 0; d < D; d++) stx1(OUT(0), yh, (b * S + q0 + i) * D + d, ob[i * D + d] / sums[i]);
    }
    free(sc); free(ap); free(kp); free(vp); free(ob);
}
static void sdpa_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t BH = P(0), S = P(1), D = P(2);
    sdpac_t c = {g, op};
    par(BH * ((S + 31) / 32), BH * S * S * D, sdpa_range, &c, (S + 31) / 32 > 4 ? 2 : 1);
}


/* ======================================================================================== graph fusion ======= */
static int const_ones(mbpi_graph *g, int t)
{
    const mbpi_tensor *x = &g->t[t];
    if (x->kind != TK_CONST) return 0;
    for (int64_t i = 0; i < x->nelem; i++)
        if (ldx1(x->data, x->dtype == DT_F16, i) != 1.0f) return 0;
    return 1;
}
/* im2col -> quantize_rows_s8 -> int8 GEMM chains (consecutive ops, single consumers, no aliasing of the GEMM outputs
 * with what the fused pack phase reads): the GEMM's pack phase produces the quantised rows; the producers are skipped
 * (impl 2) unless --check runs (then they still run and are checked, and the GEMM's fused result is checked against
 * the reference GEMM on their outputs). */
static int n_readers(mbpi_graph *g, int t)
{
    int n = 0;
    for (int i = 0; i < g->n_ops; i++)
        for (int j = 0; j < g->ops[i].nin; j++) n += g->ops[i].in[j] == t;
    for (int j = 0; j < g->n_out; j++) n += g->outputs[j] == t;
    return n;
}
static int overlap(mbpi_graph *g, int a, int b)
{
    const uint8_t *pa = g->t[a].data, *pb = g->t[b].data;
    const size_t na = (size_t)g->t[a].nelem * mbpi_esz(g->t[a].dtype), nb = (size_t)g->t[b].nelem * mbpi_esz(g->t[b].dtype);
    return pa < pb + nb && pb < pa + na;
}
int k3_neon_fuse_mode = 1;           /* --neon-fuse 0: off */
static int hlin_fuse(mbpi_graph *g);
int k3_neon_fuse(mbpi_graph *g)
{
    int nf = 0;
    if (!k3_neon_fuse_mode) return 0;
    nf += hlin_fuse(g);
    for (int i = 1; i < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i], *q = &g->ops[i - 1];
        if (!op->impl || (op->kind != K_LINEAR_DQ_S8 && op->kind != K_LINEAR3_DQ_S8 && op->kind != K_LINEAR_DQ_ADD_S8)) continue;
        if (q->kind != K_QUANTIZE_ROWS_S8 || !q->impl || q->out[0] != op->in[0] || q->out[1] != op->in[1]) continue;
        if (n_readers(g, q->out[0]) != 1 || q->ip[0] != op->ip[0] || q->ip[1] != op->ip[1]) continue;
        int bad = 0;
        for (int j = 0; j < op->nout; j++) bad |= overlap(g, op->out[j], q->in[0]) || overlap(g, op->out[j], q->in[1]) || overlap(g, op->out[j], q->out[1]);
        if (bad) continue;
        gemm_t *G = op->prep.wpack;
        G->qop = i - 1;
        G->ci_ones = const_ones(g, q->in[1]);
        if (!k3_check_on) { q->impl = 2; q->nfused = 1; }
        nf++;
        if (i >= 2) {
            mbpi_op *c = &g->ops[i - 2];
            if (c->kind == K_IM2COL && c->impl && c->out[0] == q->in[0] && n_readers(g, c->out[0]) == 1 && c->ip[3] * c->ip[4] == op->ip[0]) {
                int bad2 = 0;
                for (int j = 0; j < op->nout; j++) bad2 |= overlap(g, op->out[j], c->in[0]);
                if (!bad2) { G->iop = i - 2; if (!k3_check_on) { c->impl = 2; c->nfused = 1; } }
            }
        }
    }
    return nf;
}


/* ===================================================================================== fused attention ======= */
/* QK^T [-> * c] [-> + mask] -> softmax -> PV chains (kern_attn.c's matcher, ISA independent) and sdpa ops, one fused op
 * (impl 3 on the last op, impl 2 on the others). --attn 1: fp32 (FMA GEMM tiles, scores and probabilities kept in fp32 in
 * cache: a numerics change against the unfused chain, which rounds them to the storage type); --attn 3: int8 (sdot):
 * Q per row, K with its channel mean removed (softmax-invariant) per key row, P as round(127 p) per row (row max p = 1),
 * V per channel; output divided by the sum of the quantised probabilities. Opt-in numerics. */
int k3_attn_mode = 0;
int k3_attn_i8_min = 128;
int k3_attn_h16, k3_attn_grp, k3_attn_qkf, k3_attn_pvst, k3_attn_smf, k3_attn_xpp, k3_attn_m1lm, k3_attn_m1rb, k3_attn_m1f;
int k3_attn_p16 = 0;          /* --attn-p16 1 (mode 3): probabilities as 16 bit (two sdot passes) */
typedef struct {
    int B0, B1, M, N, D, DV, NB;
    int qt, kt, vt, ot, mt;
    int64_t qo, qs0, qs1, qsm, ko, ks0, ks1, ksn, vo, vs0, vs1, vsn, oo, os0, os1, osm;
    float scale;
    int64_t *mrow, msn;
    int mask_shared;
    int ops[5], oimpl[5], nops, mode;
    int f16, nh, hid[5];
    float *hbuf[5];
    /* NEON */
    int64_t Np, Dp4, Np4, DVp;     /* keys padded to NR; D, N padded to 4; DV padded to NR */
    float *kp, *vp;                /* fp32 mode: per batch K^T panels [D][Np], V panels [N][DVp] */
    int8_t *k8, *v8;               /* int8 mode: per batch B panels (keys x Dp4), (dv x Np4) */
    float *sk, *sv, *kmean;        /* per batch key scales [Np], V channel scales [DVp], K channel means [D] */
    int32_t *vcs;                  /* int8 mode, 16-bit P: per batch column sums of V8 [DVp] */
    int small;                     /* fp32 mode, set by hlin_fuse (--neon-h16 graphs): heads of <= 64 x 64 x 64 in one
                                      dispatch, operands widened per head (attn_small_range) */
} attn_d;
/* ======================================================================== matching */
static int64_t tbytes(mbpi_graph *g, int id) { return g->t[id].nelem * (int64_t)mbpi_esz(g->t[id].dtype); }
static int a_overlap(mbpi_graph *g, int a, int b)
{
    const char *pa = g->t[a].data, *pb = g->t[b].data;
    return pa < pb + tbytes(g, b) && pb < pa + tbytes(g, a);
}

/* the next op after `from` that reads tensor `t` (same data pointer and size); -1 if none */
static int next_reader(mbpi_graph *g, int from, int t, int *slot)
{
    for (int j = from + 1; j < g->n_ops; j++)
        for (int s = 0; s < g->ops[j].nin; s++) {
            int u = g->ops[j].in[s];
            if (g->t[u].data == g->t[t].data && g->t[u].nelem == g->t[t].nelem) { *slot = s; return j; }
        }
    return -1;
}

static int bmm_contig_out(const int64_t *p)        /* C = [B0][B1][M][N] dense */
{
    const int64_t B1 = p[1], M = p[2], N = p[4];
    return p[15] == 0 && p[19] == 1 && p[18] == N && (B1 == 1 || p[17] == M * N) &&
           (p[0] == 1 || p[16] == B1 * M * N) && p[20] == p[0] * B1 * M * N;
}

static attn_d *match_chain(mbpi_graph *g, int i0)
{
    mbpi_op *b1 = &g->ops[i0];
    const int64_t *p = b1->ip;
    if (b1->kind != K_BMM_STRIDED || p[9] != 1 || p[13] != 1 || !bmm_contig_out(p)) return NULL;
    attn_d a = {0};
    a.B0 = (int)p[0]; a.B1 = (int)p[1]; a.M = (int)p[2]; a.D = (int)p[3]; a.N = (int)p[4];
    a.qt = b1->in[0]; a.kt = b1->in[1];
    a.qo = p[5]; a.qs0 = p[6]; a.qs1 = p[7]; a.qsm = p[8];
    a.ko = p[10]; a.ks0 = p[11]; a.ks1 = p[12]; a.ksn = p[14];
    a.scale = 1.0f;
    a.mt = -1;
    a.ops[a.nops++] = i0;
    int cur = b1->out[0], j, slot;
    int64_t rows = (int64_t)a.B0 * a.B1 * a.M;
    for (;;) {
        j = next_reader(g, a.ops[a.nops - 1], cur, &slot);
        if (j < 0 || a.nops >= 4) return NULL;
        mbpi_op *o = &g->ops[j];
        if (o->kind == K_MUL_SCALAR && o->ip[0] == rows * a.N && a.nops == 1) {
            a.scale = (float)o->fp[0];
        } else if (o->kind == K_EWISE2 && o->ip[0] == 0 && o->fp[0] == 1.0 && a.mt < 0) {
            const int64_t *d = o->ip + 1, *sa = o->ip + 7 + 6 * slot, *sb = o->ip + 7 + 6 * (1 - slot);
            int64_t n = 1, st = 1;
            for (int k = 5; k >= 0; k--) {                   /* chain operand dense in the 6-d space */
                if (d[k] > 1 && sa[k] != st) return NULL;
                st *= d[k];
                n *= d[k];
            }
            if (n != rows * a.N || d[5] % a.N || (sb[5] != 0 && sb[5] != 1)) return NULL;
            a.mt = o->in[1 - slot];
            a.msn = sb[5];
            a.mrow = malloc(sizeof(int64_t) * rows);
            for (int64_t r = 0; r < rows; r++) {
                int64_t f = r * a.N, i5 = f % d[5], t = f / d[5], off = i5 * sb[5];
                for (int k = 4; k >= 0; k--) { off += (t % d[k]) * sb[k]; t /= d[k]; }
                a.mrow[r] = off;
            }
            a.mask_shared = 1;
            for (int64_t r = 0; r < rows; r++)
                if (a.mrow[r] != a.mrow[r % a.M]) { a.mask_shared = 0; break; }
        } else if (o->kind == K_SOFTMAX && o->ip[0] == rows && o->ip[1] == a.N) {
            a.ops[a.nops++] = j;
            cur = o->out[0];
            break;
        } else return NULL;
        a.ops[a.nops++] = j;
        cur = o->out[0];
    }
    /* final bmm: A = the softmax output, dense [B0][B1][M][N]; V with unit dv stride; O unit dv stride */
    int jb = -1;
    for (int k = a.ops[a.nops - 1] + 1; k < g->n_ops && jb < 0; k++) {
        mbpi_op *o = &g->ops[k];
        for (int s = 0; s < o->nin; s++)
            if (a_overlap(g, o->in[s], cur)) {
                if (o->kind != K_BMM_STRIDED || s != 0) return NULL;
                jb = k;
                break;
            }
    }
    if (jb < 0) return NULL;
    mbpi_op *b2 = &g->ops[jb];
    const int64_t *q = b2->ip;
    const char *pa = (const char *)g->t[b2->in[0]].data + q[5] * (int64_t)mbpi_esz(g->t[b2->in[0]].dtype);
    if (pa != (const char *)g->t[cur].data || q[0] != a.B0 || q[1] != a.B1 || q[2] != a.M || q[3] != a.N ||
        q[9] != 1 || q[8] != a.N || (a.B1 > 1 && q[7] != (int64_t)a.M * a.N) ||
        (a.B0 > 1 && q[6] != (int64_t)a.B1 * a.M * a.N) || q[14] != 1 || q[19] != 1)
        return NULL;
    a.DV = (int)q[4];
    a.vt = b2->in[1]; a.vo = q[10]; a.vs0 = q[11]; a.vs1 = q[12]; a.vsn = q[13];
    a.ot = b2->out[0]; a.oo = q[15]; a.os0 = q[16]; a.os1 = q[17]; a.osm = q[18];
    a.ops[a.nops++] = jb;
    /* intermediates (every chain op's output but the last) read by nothing outside the chain, not outputs;
     * Q, K, V, mask not written between the first and the last chain op */
    for (int c = 0; c < a.nops - 1; c++) {
        int t = g->ops[a.ops[c]].out[0];
        for (int k = 0; k < g->n_ops; k++) {
            int inchain = 0;
            for (int e = 0; e < a.nops; e++) inchain |= a.ops[e] == k;
            if (inchain) continue;
            for (int s = 0; s < g->ops[k].nin; s++)
                if (a_overlap(g, g->ops[k].in[s], t)) return NULL;
        }
        for (int s = 0; s < g->n_out; s++)
            if (a_overlap(g, g->outputs[s], t)) return NULL;
    }
    for (int k = a.ops[0] + 1; k < jb; k++) {
        int inchain = 0;
        for (int e = 0; e < a.nops; e++) inchain |= a.ops[e] == k;
        if (inchain) continue;
        for (int s = 0; s < g->ops[k].nout; s++) {
            int w = g->ops[k].out[s];
            if (a_overlap(g, w, a.qt) || a_overlap(g, w, a.kt) || a_overlap(g, w, a.vt) || (a.mt >= 0 && a_overlap(g, w, a.mt)))
                return NULL;
        }
    }
    attn_d *r = malloc(sizeof a);
    *r = a;
    return r;
}

static attn_d *match_sdpa(mbpi_graph *g, int i)
{
    mbpi_op *o = &g->ops[i];
    attn_d a = {0};
    const int BH = (int)o->ip[0], S = (int)o->ip[1], D = (int)o->ip[2], T = o->ip[3] ? (int)o->ip[3] : S;   /* T: Skv (vq-ports) */
    a.B0 = 1; a.B1 = BH; a.M = S; a.N = T; a.D = D; a.DV = D;
    a.qt = o->in[0]; a.kt = o->in[1]; a.vt = o->in[2]; a.ot = o->out[0]; a.mt = -1;
    a.qs1 = a.os1 = (int64_t)S * D;
    a.ks1 = a.vs1 = (int64_t)T * D;
    a.qsm = a.ksn = a.vsn = a.osm = D;
    a.scale = 1.0f / sqrtf((float)D);
    a.ops[a.nops++] = i;
    attn_d *r = malloc(sizeof a);
    *r = a;
    return r;
}


static int64_t aq_off(const attn_d *a, int64_t b, int64_t m) { return a->qo + (b / a->B1) * a->qs0 + (b % a->B1) * a->qs1 + m * a->qsm; }
static int64_t ak_off(const attn_d *a, int64_t b, int64_t n) { return a->ko + (b / a->B1) * a->ks0 + (b % a->B1) * a->ks1 + n * a->ksn; }
static int64_t av_off(const attn_d *a, int64_t b, int64_t n) { return a->vo + (b / a->B1) * a->vs0 + (b % a->B1) * a->vs1 + n * a->vsn; }
static int64_t ao_off(const attn_d *a, int64_t b, int64_t m) { return a->oo + (b / a->B1) * a->os0 + (b % a->B1) * a->os1 + m * a->osm; }

typedef struct { mbpi_graph *g; attn_d *a; } attnc_t;
/* per batch operand preparation */
static void attn_prep_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    attnc_t *c = vc;
    mbpi_graph *g = c->g;
    attn_d *a = c->a;
    const void *K = mbpi_ptr(g, a->kt), *V = mbpi_ptr(g, a->vt);
    const int kh = DT(a->kt) == DT_F16, vh = DT(a->vt) == DT_F16;
    const int64_t D = a->D, N = a->N, DV = a->DV;
    float *row = amalloc((size_t)(D > DV ? D : DV) * 4 + 64);
    for (int64_t b = b0; b < b1; b++) {
        if (a->mode == 1) {
            sg_t s = {0};
            s.K = D; s.N = N; s.b = (const uint8_t *)K + ak_off(a, b, 0) * (kh ? 2 : 4); s.bh = kh; s.bks = 1; s.bns = a->ksn;
            float *kp = a->kp + b * D * a->Np;
            for (int64_t n0 = 0; n0 < a->Np; n0 += NR) sg_packB(&s, n0, kp + n0 * D);
            sg_t t = {0};
            t.K = N; t.N = DV; t.b = (const uint8_t *)V + av_off(a, b, 0) * (vh ? 2 : 4); t.bh = vh; t.bks = a->vsn; t.bns = 1;
            float *vp = a->vp + b * N * a->DVp;
            for (int64_t n0 = 0; n0 < a->DVp; n0 += NR) sg_packB(&t, n0, vp + n0 * N);
            continue;
        }
        /* int8: K channel means, K' = K - mean quantised per key row, V per channel */
        float *km = a->kmean + b * D, *sk = a->sk + b * a->Np, *sv = a->sv + b * a->DVp;
        for (int64_t d = 0; d < D; d++) km[d] = 0.0f;
        for (int64_t n = 0; n < N; n++) {
            widen(row, (const uint8_t *)K + ak_off(a, b, n) * (kh ? 2 : 4), kh, D);
            for (int64_t d = 0; d < D; d++) km[d] += row[d];
        }
        for (int64_t d = 0; d < D; d++) km[d] /= (float)N;
        int8_t *k8 = a->k8 + b * a->Np * a->Dp4;
        memset(k8, 0, (size_t)(a->Np * a->Dp4));
        for (int64_t n = 0; n < a->Np; n++) {
            if (n >= N) { sk[n] = 0.0f; continue; }
            widen(row, (const uint8_t *)K + ak_off(a, b, n) * (kh ? 2 : 4), kh, D);
            float mx = 0.0f;
            for (int64_t d = 0; d < D; d++) { row[d] -= km[d]; mx = fabsf(row[d]) > mx ? fabsf(row[d]) : mx; }
            const float s = mx > 0 ? mx / 127.0f : 1.0f, inv = 1.0f / s;
            sk[n] = s;
            const int64_t p = n / NR, cc = n % NR;
            for (int64_t d = 0; d < D; d++)
                k8[((p * (a->Dp4 / 4) + d / 4) * NR + cc) * 4 + (d & 3)] = (int8_t)lrintf(row[d] * inv);
        }
        int8_t *v8 = a->v8 + b * a->DVp * a->Np4;
        memset(v8, 0, (size_t)(a->DVp * a->Np4));
        float *vmx = row;
        for (int64_t d = 0; d < DV; d++) vmx[d] = 0.0f;
        for (int64_t n = 0; n < N; n++)
            for (int64_t d = 0; d < DV; d++) { const float x = fabsf(ldx1(V, vh, av_off(a, b, n) + d)); vmx[d] = x > vmx[d] ? x : vmx[d]; }
        for (int64_t d = 0; d < a->DVp; d++) sv[d] = d < DV && vmx[d] > 0 ? vmx[d] / 127.0f : (d < DV ? 1.0f : 0.0f);
        int32_t *cs = a->vcs + b * a->DVp;
        for (int64_t d = 0; d < a->DVp; d++) cs[d] = 0;
        for (int64_t n = 0; n < N; n++)
            for (int64_t d = 0; d < DV; d++) {
                const int8_t q = (int8_t)lrintf(ldx1(V, vh, av_off(a, b, n) + d) / sv[d]);
                v8[(((d / NR) * (a->Np4 / 4) + n / 4) * NR + d % NR) * 4 + (n & 3)] = q;
                cs[d] += q;
            }
    }
    free(row);
}

#define ARB 32
static void attn_unit_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    attnc_t *c = vc;
    mbpi_graph *g = c->g;
    attn_d *a = c->a;
    const int64_t nrb = (a->M + ARB - 1) / ARB, N = a->N, D = a->D, DV = a->DV, Np = a->Np;
    const int qh = DT(a->qt) == DT_F16, oh = DT(a->ot) == DT_F16, mh = a->mt >= 0 && DT(a->mt) == DT_F16;
    const void *Q = mbpi_ptr(g, a->qt), *Mk = a->mt >= 0 ? mbpi_ptr(g, a->mt) : NULL;
    void *O = mbpi_ptr(g, a->ot);
    float *S = amalloc((size_t)ARB * Np * 4), *ap = amalloc((size_t)(D > N ? D : N) * MR * 4 + (size_t)a->Np4 * MR);
    float *ob = amalloc((size_t)ARB * a->DVp * 4), sums[ARB], qs[ARB];
    int8_t *qa = amalloc((size_t)ARB * (a->Dp4 > a->Np4 ? a->Dp4 : a->Np4) * 2 + 64);
    int8_t *pa = amalloc((size_t)MR * a->Np4 * 2 + 64), *pl = amalloc((size_t)ARB * a->Np4 + 64);
    float *qrow = amalloc((size_t)D * 4 + 64);
    float tf[MR * NR] __attribute__((aligned(64)));
    int32_t ti[MR * NR] __attribute__((aligned(64)));
    for (int64_t u = u0; u < u1; u++) {
        const int64_t b = u / nrb, m0 = (u % nrb) * ARB, mn = a->M - m0 < ARB ? a->M - m0 : ARB;
        /* scores S[i][n] (scaled), padding keys -inf */
        if (a->mode == 1) {
            sg_t s = {0};
            s.M = mn; s.K = D; s.N = Np;
            s.a = (const uint8_t *)Q + aq_off(a, b, m0) * (qh ? 2 : 4); s.ah = qh; s.ams = a->qsm; s.aks = 1;
            s.c = S; s.cms = Np; s.cns = 1; s.alpha = a->scale;
            const float *kp = a->kp + b * D * Np;
            for (int64_t i0 = 0; i0 < mn; i0 += MR) {
                sg_packA(&s, i0, ap);
                for (int64_t n0 = 0; n0 < Np; n0 += NR) { sk_f32(ap, kp + n0 * D, D, tf); sg_store(&s, tf, i0, n0); }
            }
        } else {
            const float *km = a->kmean + b * D, *sk = a->sk + b * Np;
            for (int64_t i = 0; i < mn; i++) {           /* Q rows quantised per row (mean removal is on K only) */
                widen(qrow, (const uint8_t *)Q + aq_off(a, b, m0 + i) * (qh ? 2 : 4), qh, D);
                float mx = 0.0f;
                for (int64_t d = 0; d < D; d++) mx = fabsf(qrow[d]) > mx ? fabsf(qrow[d]) : mx;
                qs[i] = mx > 0 ? mx / 127.0f : 1.0f;
                const float inv = 1.0f / qs[i];
                int8_t *y = qa + i * a->Dp4;
                for (int64_t d = 0; d < a->Dp4; d++) y[d] = d < D ? (int8_t)lrintf(qrow[d] * inv) : 0;
            }
            (void)km;
            const int8_t *k8 = a->k8 + b * Np * a->Dp4;
            for (int64_t i0 = 0; i0 < mn; i0 += MR) {
                const int8_t *rows[MR];
                for (int r = 0; r < MR; r++) rows[r] = i0 + r < mn ? qa + (i0 + r) * a->Dp4 : NULL;
                pack_rows8(rows, a->Dp4, a->Dp4, pa);
                for (int64_t n0 = 0; n0 < Np; n0 += NR) {
                    kern_i8(pa, k8 + n0 * a->Dp4, a->Dp4 / 4, ti);
                    const int64_t mr = mn - i0 < MR ? mn - i0 : MR;
                    for (int64_t r = 0; r < mr; r++) {
                        const float32x4_t f = vdupq_n_f32(qs[i0 + r] * a->scale);
                        for (int j = 0; j < NR; j += 4)
                            vst1q_f32(S + (i0 + r) * Np + n0 + j, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(ti + r * NR + j)), f), vld1q_f32(sk + n0 + j)));
                    }
                }
            }
        }
        /* mask, softmax (vector exp), padding keys excluded */
        for (int64_t i = 0; i < mn; i++) {
            float *r = S + i * Np;
            if (Mk) {
                const int64_t mo = a->mrow[b * a->M + m0 + i];
                for (int64_t n = 0; n < N; n++) r[n] += ldx1(Mk, mh, mo + n * a->msn);
            }
            for (int64_t n = N; n < Np; n++) r[n] = -INFINITY;
            float32x4_t mx = vdupq_n_f32(-INFINITY);
            for (int64_t n = 0; n < Np; n += 4) mx = vmaxq_f32(mx, vld1q_f32(r + n));
            const float32x4_t vm = vdupq_n_f32(vmaxvq_f32(mx));
            float32x4_t vs = vdupq_n_f32(0.0f);
            for (int64_t n = 0; n < Np; n += 4) { const float32x4_t e = vexpq(vsubq_f32(vld1q_f32(r + n), vm)); vst1q_f32(r + n, e); vs = vaddq_f32(vs, e); }
            sums[i] = vaddvq_f32(vs);
        }
        /* O = P V */
        if (a->mode == 1) {
            sg_t s = {0};
            s.M = mn; s.K = N; s.N = a->DVp;
            s.a = S; s.ams = Np; s.aks = 1;
            s.c = ob; s.cms = a->DVp; s.cns = 1; s.alpha = 1.0f;
            const float *vp = a->vp + b * N * a->DVp;
            for (int64_t i0 = 0; i0 < mn; i0 += MR) {
                sg_packA(&s, i0, ap);
                for (int64_t n0 = 0; n0 < a->DVp; n0 += NR) { sk_f32(ap, vp + n0 * N, N, tf); sg_store(&s, tf, i0, n0); }
            }
        } else {
            /* P quantised: q = round(127 p) (row max p = 1); the row sum of q replaces the fp32 sum */
            const int8_t *v8 = a->v8 + b * a->DVp * a->Np4;
            const float *sv = a->sv + b * a->DVp;
            for (int64_t i = 0; i < mn; i++) {
                const float *r = S + i * Np;
                int8_t *y = pl + i * a->Np4;
                int32_t qsum = 0;
                for (int64_t n = 0; n < a->Np4; n++) { const int q = n < N ? (int)lrintf(r[n] * 127.0f) : 0; y[n] = (int8_t)q; qsum += q; }
                sums[i] = (float)qsum;
            }
            for (int64_t i0 = 0; i0 < mn; i0 += MR) {
                const int8_t *rows[MR];
                for (int r = 0; r < MR; r++) rows[r] = i0 + r < mn ? pl + (i0 + r) * a->Np4 : NULL;
                pack_rows8(rows, a->Np4, a->Np4, pa);
                for (int64_t n0 = 0; n0 < a->DVp; n0 += NR) {
                    kern_i8(pa, v8 + n0 * a->Np4, a->Np4 / 4, ti);
                    const int64_t mr = mn - i0 < MR ? mn - i0 : MR;
                    for (int64_t r = 0; r < mr; r++)
                        for (int j = 0; j < NR; j += 4)
                            vst1q_f32(ob + (i0 + r) * a->DVp + n0 + j, vmulq_f32(vcvtq_f32_s32(vld1q_s32(ti + r * NR + j)), vld1q_f32(sv + n0 + j)));
                }
            }
        }
        for (int64_t i = 0; i < mn; i++) {
            const float inv = 1.0f / sums[i];
            const float32x4_t vi = vdupq_n_f32(inv);
            const int64_t o = ao_off(a, b, m0 + i);
            int64_t d = 0;
            for (; d + 4 <= DV; d += 4) stx4(O, oh, o + d, vmulq_f32(vld1q_f32(ob + i * a->DVp + d), vi));
            for (; d < DV; d++) stx1(O, oh, o + d, ob[i * a->DVp + d] * inv);
        }
    }
    free(S); free(ap); free(ob); free(qa); free(pa); free(pl); free(qrow);
}

int k3_attn_fuse(mbpi_graph *g)
{
    if (!k3_attn_mode) return 0;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        attn_d *a = NULL;
        if (g->ops[i].kind == K_SDPA) a = match_sdpa(g, i);
        else if (g->ops[i].kind == K_BMM_STRIDED && g->ops[i].impl != 2) a = match_chain(g, i);
        if (!a) continue;
        a->mode = k3_attn_mode == 3 ? 3 : k3_attn_mode == 5 ? (a->N >= k3_attn_i8_min ? 3 : 1) : 1;
        a->NB = a->B0 * a->B1;
        a->Np = rup(a->N, NR);
        a->Dp4 = rup(a->D, 4);
        a->Np4 = rup(a->N, 4);
        a->DVp = rup(a->DV, NR);
        if (a->mode == 1) {
            a->kp = amalloc((size_t)a->NB * a->D * a->Np * 4);
            a->vp = amalloc((size_t)a->NB * a->N * a->DVp * 4);
        } else {
            a->k8 = amalloc((size_t)a->NB * a->Np * a->Dp4);
            a->v8 = amalloc((size_t)a->NB * a->DVp * a->Np4);
            a->sk = amalloc((size_t)a->NB * a->Np * 4);
            a->sv = amalloc((size_t)a->NB * a->DVp * 4);
            a->kmean = amalloc((size_t)a->NB * a->D * 4);
            a->vcs = amalloc((size_t)a->NB * a->DVp * 4);
        }
        for (int e = 0; e < a->nops; e++) a->oimpl[e] = g->ops[a->ops[e]].impl;
        for (int e = 0; e < a->nops - 1; e++) g->ops[a->ops[e]].impl = 2;
        mbpi_op *h = &g->ops[a->ops[a->nops - 1]];
        h->impl = 3;
        h->prep.wpack = a;
        n++;
    }
    return n;
}
/* small heads: one unit per batch; Q, K, V rows widened into local fp32 arrays; scores by vector dot products (scaled,
 * mask added), softmax with the vector exp, P V row by row, output times 1 / sum (the mode-1 arithmetic up to the
 * summation order inside the dot products) */
#define ASM 64
#define ASR 8          /* query rows per unit */
static void attn_small_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    attnc_t *c = vc;
    mbpi_graph *g = c->g;
    attn_d *a = c->a;
    const int64_t M = a->M, N = a->N, D = a->D, DV = a->DV;
    const int qh = DT(a->qt) == DT_F16, kh = DT(a->kt) == DT_F16, vh = DT(a->vt) == DT_F16, oh = DT(a->ot) == DT_F16;
    const int mh = a->mt >= 0 && DT(a->mt) == DT_F16;
    const void *Q = mbpi_ptr(g, a->qt), *Kt = mbpi_ptr(g, a->kt), *V = mbpi_ptr(g, a->vt), *Mk = a->mt >= 0 ? mbpi_ptr(g, a->mt) : NULL;
    void *O = mbpi_ptr(g, a->ot);
    float k[ASM * ASM] __attribute__((aligned(16))), v[ASM * ASM] __attribute__((aligned(16)));
    float q[ASM + 4] __attribute__((aligned(16))), sc[ASM + 4] __attribute__((aligned(16))), o[ASM + 4] __attribute__((aligned(16)));
    const int64_t D4 = (D + 3) / 4 * 4, DV4 = (DV + 3) / 4 * 4, N4 = (N + 3) / 4 * 4;
    const float32x4_t sca = vdupq_n_f32(a->scale);
    const int64_t nrb = (M + ASR - 1) / ASR;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t b = u / nrb, i0 = (u % nrb) * ASR, i1 = i0 + ASR < M ? i0 + ASR : M;
        for (int64_t n = 0; n < N; n++) {
            widen(k + n * D4, (const uint8_t *)Kt + ak_off(a, b, n) * (kh ? 2 : 4), kh, D);
            for (int64_t d = D; d < D4; d++) k[n * D4 + d] = 0.0f;
            widen(v + n * DV4, (const uint8_t *)V + av_off(a, b, n) * (vh ? 2 : 4), vh, DV);
            for (int64_t d = DV; d < DV4; d++) v[n * DV4 + d] = 0.0f;
        }
        for (int64_t i = i0; i < i1; i++) {
            widen(q, (const uint8_t *)Q + aq_off(a, b, i) * (qh ? 2 : 4), qh, D);
            for (int64_t d = D; d < D4; d++) q[d] = 0.0f;
            for (int64_t n = 0; n < N; n++) {
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
                const float *kr = k + n * D4;
                int64_t d = 0;
                for (; d + 8 <= D4; d += 8) {
                    s0 = vfmaq_f32(s0, vld1q_f32(q + d), vld1q_f32(kr + d));
                    s1 = vfmaq_f32(s1, vld1q_f32(q + d + 4), vld1q_f32(kr + d + 4));
                }
                if (d < D4) s0 = vfmaq_f32(s0, vld1q_f32(q + d), vld1q_f32(kr + d));
                sc[n] = vaddvq_f32(vaddq_f32(s0, s1));
            }
            for (int64_t n = 0; n < N4; n += 4) vst1q_f32(sc + n, vmulq_f32(vld1q_f32(sc + n), sca));
            if (Mk) {
                const int64_t mo = a->mrow[b * a->M + i];
                for (int64_t n = 0; n < N; n++) sc[n] += ldx1(Mk, mh, mo + n * a->msn);
            }
            for (int64_t n = N; n < N4; n++) sc[n] = -INFINITY;
            float32x4_t mx = vdupq_n_f32(-INFINITY);
            for (int64_t n = 0; n < N4; n += 4) mx = vmaxq_f32(mx, vld1q_f32(sc + n));
            const float32x4_t vm = vdupq_n_f32(vmaxvq_f32(mx));
            float32x4_t vs = vdupq_n_f32(0.0f);
            for (int64_t n = 0; n < N4; n += 4) { const float32x4_t e = vexpq(vsubq_f32(vld1q_f32(sc + n), vm)); vst1q_f32(sc + n, e); vs = vaddq_f32(vs, e); }
            const float32x4_t vi = vdupq_n_f32(1.0f / vaddvq_f32(vs));
            for (int64_t d0 = 0; d0 < DV4; d0 += 32) {  /* 8 independent accumulators, keys outer */
                float32x4_t o0 = vdupq_n_f32(0.0f), o1 = o0, o2 = o0, o3 = o0, o4 = o0, o5 = o0, o6 = o0, o7 = o0;
                if (DV4 - d0 >= 32)
                    for (int64_t n = 0; n < N; n++) {
                        const float *vr = v + n * DV4 + d0;
                        const float p = sc[n];
                        o0 = vfmaq_n_f32(o0, vld1q_f32(vr), p); o1 = vfmaq_n_f32(o1, vld1q_f32(vr + 4), p);
                        o2 = vfmaq_n_f32(o2, vld1q_f32(vr + 8), p); o3 = vfmaq_n_f32(o3, vld1q_f32(vr + 12), p);
                        o4 = vfmaq_n_f32(o4, vld1q_f32(vr + 16), p); o5 = vfmaq_n_f32(o5, vld1q_f32(vr + 20), p);
                        o6 = vfmaq_n_f32(o6, vld1q_f32(vr + 24), p); o7 = vfmaq_n_f32(o7, vld1q_f32(vr + 28), p);
                    }
                else
                    for (int64_t d = d0; d < DV4; d += 4) {
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int64_t n = 0; n < N; n++) acc = vfmaq_n_f32(acc, vld1q_f32(v + n * DV4 + d), sc[n]);
                        vst1q_f32(o + d, vmulq_f32(acc, vi));
                    }
                if (DV4 - d0 >= 32) {
                    vst1q_f32(o + d0, vmulq_f32(o0, vi)); vst1q_f32(o + d0 + 4, vmulq_f32(o1, vi));
                    vst1q_f32(o + d0 + 8, vmulq_f32(o2, vi)); vst1q_f32(o + d0 + 12, vmulq_f32(o3, vi));
                    vst1q_f32(o + d0 + 16, vmulq_f32(o4, vi)); vst1q_f32(o + d0 + 20, vmulq_f32(o5, vi));
                    vst1q_f32(o + d0 + 24, vmulq_f32(o6, vi)); vst1q_f32(o + d0 + 28, vmulq_f32(o7, vi));
                }
            }
            const int64_t oo = ao_off(a, b, i);
            int64_t d = 0;
            for (; d + 4 <= DV; d += 4) stx4(O, oh, oo + d, vld1q_f32(o + d));
            for (; d < DV; d++) stx1(O, oh, oo + d, o[d]);
        }
    }
}

/* vq-offload (2026-12-02): binary16 FMLA attention for small heads (D % 8 == 0, D <= 64, DV == 16; fp16 Q / K / V / O),
 * opt-in numerics (NEON_ATTN16=1 at prepare, or --attn-h16k 1): S = Q K^T accumulated in binary16 over D (<= 64 terms),
 * then fp32 scale / max / exp / sum; P stored as binary16 (row max 1); O = P V with binary16 FMLA over blocks of 32
 * keys, each block's sums added in fp32; O / sum rounded once to binary16. Units = (head, 8-row block range); K^T and V
 * of the unit's head packed once per unit (keys padded to 16). NEON_ATTN16=5: exp in binary16 arithmetic (opt-in
 * variant, see the softmax block). NEON_ATTN16=2 / 3 / 4: timing probes without the exp /
 * PV / QK phase (outputs wrong). CLIPSeg's decoder (4 heads x 485 x 485, D = 16): the
 * fp32 tile path (attn_unit_range) spends 1.39 ms per layer on 4 A78. */
int k3_attn_h16k = -1;
#define AHR 8
#define AHU 8              /* units per head */
typedef __fp16 hf_t;
static void attn_h16_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    attnc_t *c = vc;
    mbpi_graph *g = c->g;
    attn_d *a = c->a;
    const int64_t M = a->M, N = a->N, D = a->D, Np = (N + 15) & ~(int64_t)15;
    const hf_t *Q = mbpi_ptr(g, a->qt), *K = mbpi_ptr(g, a->kt), *V = mbpi_ptr(g, a->vt);
    hf_t *O = mbpi_ptr(g, a->ot);
    hf_t *kt = amalloc((size_t)(D * Np) * 2 + 64), *vv = amalloc((size_t)(Np * 16) * 2 + 64);
    hf_t *P = amalloc((size_t)(AHR * Np) * 2 + 64);
    float *S = amalloc((size_t)(AHR * Np) * 4 + 64);
    const int64_t rows_per = ((M + AHU - 1) / AHU + AHR - 1) / AHR * AHR;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t b = u / AHU, r0 = (u % AHU) * rows_per, r1 = r0 + rows_per < M ? r0 + rows_per : M;
        if (r0 >= r1) continue;
        /* pack K^T [D][Np] and V [Np][16] (zero padding) */
        for (int64_t n = 0; n < Np; n++) {
            const hf_t *kr = n < N ? K + ak_off(a, b, n) : NULL;
            for (int64_t d = 0; d < D; d++) kt[d * Np + n] = kr ? kr[d] : (hf_t)0;
            const hf_t *vr = n < N ? V + av_off(a, b, n) : NULL;
            if (vr) { vst1q_f16(vv + n * 16, vld1q_f16(vr)); vst1q_f16(vv + n * 16 + 8, vld1q_f16(vr + 8)); }
            else { vst1q_f16(vv + n * 16, vdupq_n_f16(0)); vst1q_f16(vv + n * 16 + 8, vdupq_n_f16(0)); }
        }
        for (int64_t i0 = r0; i0 < r1; i0 += AHR) {
            const int64_t mr = r1 - i0 < AHR ? r1 - i0 : AHR;
            const hf_t *qr[AHR];
            for (int r = 0; r < AHR; r++) qr[r] = Q + aq_off(a, b, i0 + (r < mr ? r : 0));
            /* S = Q K^T (binary16 accumulation over D) */
            for (int64_t n0 = 0; n0 < (k3_attn_h16k == 4 ? 0 : Np); n0 += 16) {   /* probe 4: no QK (outputs wrong) */
                float16x8_t c0[AHR], c1[AHR];
                for (int r = 0; r < AHR; r++) { c0[r] = vdupq_n_f16(0); c1[r] = vdupq_n_f16(0); }
                for (int64_t d = 0; d < D; d++) {
                    const float16x8_t k0 = vld1q_f16(kt + d * Np + n0), k1 = vld1q_f16(kt + d * Np + n0 + 8);
                    for (int r = 0; r < AHR; r++) {
                        const hf_t qv = qr[r][d];
                        c0[r] = vfmaq_n_f16(c0[r], k0, qv);
                        c1[r] = vfmaq_n_f16(c1[r], k1, qv);
                    }
                }
                for (int r = 0; r < AHR; r++) {
                    float *sr = S + r * Np + n0;
                    vst1q_f32(sr, vcvt_f32_f16(vget_low_f16(c0[r])));
                    vst1q_f32(sr + 4, vcvt_high_f32_f16(c0[r]));
                    vst1q_f32(sr + 8, vcvt_f32_f16(vget_low_f16(c1[r])));
                    vst1q_f32(sr + 12, vcvt_high_f32_f16(c1[r]));
                }
            }
            float sums[AHR];
            if (k3_attn_h16k == 5) {
                /* variant 5: scores rounded to binary16, exp in binary16 arithmetic (2^t = 2^n p(r), degree-3, t < -14
                 * flushed to 0), sums in fp32 */
                const float16x8_t sl = vdupq_n_f16((hf_t)(a->scale * 1.44269504f)), c1 = vdupq_n_f16((hf_t)0.6931472f),
                                  c2 = vdupq_n_f16((hf_t)0.2402265f), c3 = vdupq_n_f16((hf_t)0.0555041f),
                                  one = vdupq_n_f16((hf_t)1.0f), lo = vdupq_n_f16((hf_t)-14.0f);
                for (int r = 0; r < AHR; r++) {
                    float *sr = S + r * Np;
                    hf_t *pr = P + r * Np;
                    float32x4_t mx4 = vdupq_n_f32(-INFINITY);
                    int64_t n = 0;
                    for (; n + 4 <= N; n += 4) mx4 = vmaxq_f32(mx4, vld1q_f32(sr + n));
                    float m1 = vmaxvq_f32(mx4);
                    for (; n < N; n++) m1 = sr[n] > m1 ? sr[n] : m1;
                    for (n = N; n < Np; n++) sr[n] = -INFINITY;
                    const float32x4_t vm = vdupq_n_f32(m1);
                    float32x4_t vs = vdupq_n_f32(0.0f);
                    for (n = 0; n < Np; n += 8) {
                        const float16x8_t d = vcombine_f16(vcvt_f16_f32(vsubq_f32(vld1q_f32(sr + n), vm)),
                                                           vcvt_f16_f32(vsubq_f32(vld1q_f32(sr + n + 4), vm)));
                        float16x8_t t = vmulq_f16(d, sl);
                        const uint16x8_t z = vcltq_f16(t, lo);
                        t = vmaxq_f16(t, lo);
                        const float16x8_t nn = vrndnq_f16(t), rr = vsubq_f16(t, nn);
                        float16x8_t pp = vfmaq_f16(c2, c3, rr);
                        pp = vfmaq_f16(c1, pp, rr);
                        pp = vfmaq_f16(one, pp, rr);
                        const int16x8_t e = vshlq_n_s16(vcvtq_s16_f16(nn), 10);
                        float16x8_t ev = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(pp), e));
                        ev = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(ev), z));
                        vst1q_f16(pr + n, ev);
                        vs = vaddq_f32(vs, vaddq_f32(vcvt_f32_f16(vget_low_f16(ev)), vcvt_high_f32_f16(ev)));
                    }
                    sums[r] = vaddvq_f32(vs);
                }
            } else {
            /* softmax numerators (fp32), P in binary16 */
            const float32x4_t sca = vdupq_n_f32(a->scale);
            for (int r = 0; r < AHR; r++) {
                float *sr = S + r * Np;
                float32x4_t mx = vdupq_n_f32(-INFINITY);   /* (default: fp32 exp) */
                int64_t n = 0;
                for (; n + 4 <= N; n += 4) mx = vmaxq_f32(mx, vld1q_f32(sr + n));
                float m1 = vmaxvq_f32(mx);
                for (; n < N; n++) m1 = sr[n] > m1 ? sr[n] : m1;
                const float32x4_t vm = vdupq_n_f32(m1 * a->scale);
                float32x4_t vs = vdupq_n_f32(0.0f);
                hf_t *pr = P + r * Np;
                for (n = 0; n + 4 <= N; n += 4) {
                    const float32x4_t x = vsubq_f32(vmulq_f32(vld1q_f32(sr + n), sca), vm);
                    const float32x4_t e = k3_attn_h16k == 2 ? x : vexpq(x);          /* probe 2: no exp */
                    vs = vaddq_f32(vs, e);
                    vst1_f16(pr + n, vcvt_f16_f32(e));
                }
                float ts = vaddvq_f32(vs);
                for (; n < N; n++) { const float e = expf(sr[n] * a->scale - m1 * a->scale); ts += e; pr[n] = (hf_t)e; }
                for (; n < Np; n++) pr[n] = (hf_t)0;
                sums[r] = ts;
            }
            }
            /* O = P V: binary16 FMLA over 32-key blocks, block sums added in fp32 */
            float32x4_t o32[AHR][4];
            for (int r = 0; r < AHR; r++) for (int j = 0; j < 4; j++) o32[r][j] = vdupq_n_f32(0.0f);
            for (int64_t k0 = 0; k0 < (k3_attn_h16k == 3 ? 0 : Np); k0 += 32) {    /* probe 3: no PV */
                const int64_t k1 = k0 + 32 < Np ? k0 + 32 : Np;
                float16x8_t a0[AHR], a1[AHR];
                for (int r = 0; r < AHR; r++) { a0[r] = vdupq_n_f16(0); a1[r] = vdupq_n_f16(0); }
                for (int64_t n = k0; n < k1; n++) {
                    const float16x8_t v0 = vld1q_f16(vv + n * 16), v1 = vld1q_f16(vv + n * 16 + 8);
                    for (int r = 0; r < AHR; r++) {
                        const hf_t pv = P[r * Np + n];
                        a0[r] = vfmaq_n_f16(a0[r], v0, pv);
                        a1[r] = vfmaq_n_f16(a1[r], v1, pv);
                    }
                }
                for (int r = 0; r < AHR; r++) {
                    o32[r][0] = vaddq_f32(o32[r][0], vcvt_f32_f16(vget_low_f16(a0[r])));
                    o32[r][1] = vaddq_f32(o32[r][1], vcvt_high_f32_f16(a0[r]));
                    o32[r][2] = vaddq_f32(o32[r][2], vcvt_f32_f16(vget_low_f16(a1[r])));
                    o32[r][3] = vaddq_f32(o32[r][3], vcvt_high_f32_f16(a1[r]));
                }
            }
            for (int64_t r = 0; r < mr; r++) {
                const float32x4_t vi = vdupq_n_f32(1.0f / sums[r]);
                hf_t *orow = O + ao_off(a, b, i0 + r);
                vst1q_f16(orow, vcombine_f16(vcvt_f16_f32(vmulq_f32(o32[r][0], vi)), vcvt_f16_f32(vmulq_f32(o32[r][1], vi))));
                vst1q_f16(orow + 8, vcombine_f16(vcvt_f16_f32(vmulq_f32(o32[r][2], vi)), vcvt_f16_f32(vmulq_f32(o32[r][3], vi))));
            }
        }
    }
    free(kt); free(vv); free(P); free(S);
}
static int attn_h16_ok(mbpi_graph *g, const attn_d *a)
{
    if (k3_attn_h16k < 0) k3_attn_h16k = getenv("NEON_ATTN16") ? atoi(getenv("NEON_ATTN16")) : 0;
    if (k3_attn_h16k <= 0 || a->mode != 1 || a->mt >= 0) return 0;
    if (a->D % 8 || a->D > 64 || a->DV != 16) return 0;
    if (DT(a->qt) != DT_F16 || DT(a->kt) != DT_F16 || DT(a->vt) != DT_F16 || DT(a->ot) != DT_F16) return 0;
    return 1;
}

void k3_attn_run(mbpi_graph *g, mbpi_op *op)
{
    attn_d *a = op->prep.wpack;
    attnc_t c = {g, a};
    if (attn_h16_ok(g, a)) {
        par(a->NB * AHU, (int64_t)a->NB * a->M * a->N * (a->D + a->DV), attn_h16_range, &c, 1);
        return;
    }
    if (a->small) {
        const int64_t nrb = (a->M + ASR - 1) / ASR;
        par(a->NB * nrb, (int64_t)a->NB * a->M * a->N * (a->D + a->DV), attn_small_range, &c, 1);
        return;
    }
    par(a->NB, (int64_t)a->NB * a->N * a->D * 8, attn_prep_range, &c, 1);
    const int64_t nrb = (a->M + ARB - 1) / ARB;
    par(a->NB * nrb, (int64_t)a->NB * a->M * a->N * (a->D + a->DV), attn_unit_range, &c, 1);
}
void k3_attn_report(mbpi_graph *g, const char *tag)
{
    int n = 0;
    for (int i = 0; i < g->n_ops; i++)
        if (g->ops[i].impl == 3) {
            attn_d *a = g->ops[i].prep.wpack;
            if (!n) printf("ATTN %s mode=%d B=%dx%d M=%d N=%d D=%d DV=%d scale=%g mask=%d\n", tag, a->mode, a->B0, a->B1, a->M, a->N, a->D, a->DV, a->scale, a->mt >= 0);
            n++;
        }
    printf("ATTN %s fused_groups=%d\n", tag, n);
}
void k3_attn_verify(mbpi_graph *g, mbpi_op *op) { (void)g; (void)op; }
void k3_attn_summary(void) {}

/* Cortex-A55 variant of sk_8x12 (same operand schedule as kern_8x12_a55, FMLA by element; K steps of 8 + 12 floats) */
static void sk_8x12_a55(const float *a, const float *b, int64_t nk4, float *c)
{
    if (nk4 <= 0) { memset(c, 0, MR * NR * 4); return; }
    /* the prologue loads k4 0; every half consumes one k4 and loads the next */
    __asm__ volatile(
        "movi v8.4s, #0\n\t"
        "mov v9.16b, v8.16b\n\t"
        "mov v10.16b, v8.16b\n\t"
        "mov v11.16b, v8.16b\n\t"
        "mov v12.16b, v8.16b\n\t"
        "mov v13.16b, v8.16b\n\t"
        "mov v14.16b, v8.16b\n\t"
        "mov v15.16b, v8.16b\n\t"
        "mov v16.16b, v8.16b\n\t"
        "mov v17.16b, v8.16b\n\t"
        "mov v18.16b, v8.16b\n\t"
        "mov v19.16b, v8.16b\n\t"
        "mov v20.16b, v8.16b\n\t"
        "mov v21.16b, v8.16b\n\t"
        "mov v22.16b, v8.16b\n\t"
        "mov v23.16b, v8.16b\n\t"
        "mov v24.16b, v8.16b\n\t"
        "mov v25.16b, v8.16b\n\t"
        "mov v26.16b, v8.16b\n\t"
        "mov v27.16b, v8.16b\n\t"
        "mov v28.16b, v8.16b\n\t"
        "mov v29.16b, v8.16b\n\t"
        "mov v30.16b, v8.16b\n\t"
        "mov v31.16b, v8.16b\n\t"
        "ldr q0, [%[a]]\n\t"
        "ldr q1, [%[a], #16]\n\t"
        "ldr q2, [%[b]]\n\t"
        "ldr q3, [%[b], #16]\n\t"
        "ldr q4, [%[b], #32]\n\t"
        "add %[a], %[a], #32\n\t"
        "add %[b], %[b], #48\n\t"
        "cmp %[n], #2\n\t"
        "b.lt 2f\n\t"
        "1:\n\t"
        "fmla v8.4s, v2.4s, v0.s[0]\n\t"
        "ldr d5, [%[a]]\n\t"
        "fmla v11.4s, v2.4s, v0.s[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "fmla v14.4s, v2.4s, v0.s[2]\n\t"
        "ins v5.d[1], x9\n\t"
        "fmla v17.4s, v2.4s, v0.s[3]\n\t"
        "ldr d6, [%[a], #16]\n\t"
        "fmla v20.4s, v2.4s, v1.s[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "fmla v23.4s, v2.4s, v1.s[1]\n\t"
        "ins v6.d[1], x10\n\t"
        "fmla v26.4s, v2.4s, v1.s[2]\n\t"
        "fmla v29.4s, v2.4s, v1.s[3]\n\t"
        "fmla v9.4s, v3.4s, v0.s[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "fmla v12.4s, v3.4s, v0.s[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "fmla v15.4s, v3.4s, v0.s[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "fmla v18.4s, v3.4s, v0.s[3]\n\t"
        "ldr d7, [%[b], #32]\n\t"
        "fmla v21.4s, v3.4s, v1.s[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "fmla v24.4s, v3.4s, v1.s[1]\n\t"
        "ins v7.d[1], x12\n\t"
        "fmla v27.4s, v3.4s, v1.s[2]\n\t"
        "fmla v30.4s, v3.4s, v1.s[3]\n\t"
        "fmla v10.4s, v4.4s, v0.s[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "fmla v13.4s, v4.4s, v0.s[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "fmla v16.4s, v4.4s, v0.s[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "fmla v19.4s, v4.4s, v0.s[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "fmla v22.4s, v4.4s, v1.s[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "fmla v25.4s, v4.4s, v1.s[1]\n\t"
        "fmla v28.4s, v4.4s, v1.s[2]\n\t"
        "fmla v31.4s, v4.4s, v1.s[3]\n\t"
        "fmla v8.4s, v2.4s, v5.s[0]\n\t"
        "ldr d0, [%[a]]\n\t"
        "fmla v11.4s, v2.4s, v5.s[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "fmla v14.4s, v2.4s, v5.s[2]\n\t"
        "ins v0.d[1], x9\n\t"
        "fmla v17.4s, v2.4s, v5.s[3]\n\t"
        "ldr d1, [%[a], #16]\n\t"
        "fmla v20.4s, v2.4s, v6.s[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "fmla v23.4s, v2.4s, v6.s[1]\n\t"
        "ins v1.d[1], x10\n\t"
        "fmla v26.4s, v2.4s, v6.s[2]\n\t"
        "fmla v29.4s, v2.4s, v6.s[3]\n\t"
        "fmla v9.4s, v3.4s, v5.s[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "fmla v12.4s, v3.4s, v5.s[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "fmla v15.4s, v3.4s, v5.s[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "fmla v18.4s, v3.4s, v5.s[3]\n\t"
        "ldr d4, [%[b], #32]\n\t"
        "fmla v21.4s, v3.4s, v6.s[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "fmla v24.4s, v3.4s, v6.s[1]\n\t"
        "ins v4.d[1], x12\n\t"
        "fmla v27.4s, v3.4s, v6.s[2]\n\t"
        "fmla v30.4s, v3.4s, v6.s[3]\n\t"
        "fmla v10.4s, v7.4s, v5.s[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "fmla v13.4s, v7.4s, v5.s[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "fmla v16.4s, v7.4s, v5.s[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "fmla v19.4s, v7.4s, v5.s[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "fmla v22.4s, v7.4s, v6.s[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "fmla v25.4s, v7.4s, v6.s[1]\n\t"
        "fmla v28.4s, v7.4s, v6.s[2]\n\t"
        "fmla v31.4s, v7.4s, v6.s[3]\n\t"
        "sub %[n], %[n], #2\n\t"
        "cmp %[n], #2\n\t"
        "b.ge 1b\n\t"
        "2:\n\t"
        "cbz %[n], 3f\n\t"
        "fmla v8.4s, v2.4s, v0.s[0]\n\t"
        "ldr d5, [%[a]]\n\t"
        "fmla v11.4s, v2.4s, v0.s[1]\n\t"
        "ldr x9, [%[a], #8]\n\t"
        "fmla v14.4s, v2.4s, v0.s[2]\n\t"
        "ins v5.d[1], x9\n\t"
        "fmla v17.4s, v2.4s, v0.s[3]\n\t"
        "ldr d6, [%[a], #16]\n\t"
        "fmla v20.4s, v2.4s, v1.s[0]\n\t"
        "ldr x10, [%[a], #24]\n\t"
        "fmla v23.4s, v2.4s, v1.s[1]\n\t"
        "ins v6.d[1], x10\n\t"
        "fmla v26.4s, v2.4s, v1.s[2]\n\t"
        "fmla v29.4s, v2.4s, v1.s[3]\n\t"
        "fmla v9.4s, v3.4s, v0.s[0]\n\t"
        "ldr d2, [%[b]]\n\t"
        "fmla v12.4s, v3.4s, v0.s[1]\n\t"
        "ldr x11, [%[b], #8]\n\t"
        "fmla v15.4s, v3.4s, v0.s[2]\n\t"
        "ins v2.d[1], x11\n\t"
        "fmla v18.4s, v3.4s, v0.s[3]\n\t"
        "ldr d7, [%[b], #32]\n\t"
        "fmla v21.4s, v3.4s, v1.s[0]\n\t"
        "ldr x12, [%[b], #40]\n\t"
        "fmla v24.4s, v3.4s, v1.s[1]\n\t"
        "ins v7.d[1], x12\n\t"
        "fmla v27.4s, v3.4s, v1.s[2]\n\t"
        "fmla v30.4s, v3.4s, v1.s[3]\n\t"
        "fmla v10.4s, v4.4s, v0.s[0]\n\t"
        "ldr d3, [%[b], #16]\n\t"
        "fmla v13.4s, v4.4s, v0.s[1]\n\t"
        "ldr x13, [%[b], #24]\n\t"
        "fmla v16.4s, v4.4s, v0.s[2]\n\t"
        "add %[a], %[a], #32\n\t"
        "fmla v19.4s, v4.4s, v0.s[3]\n\t"
        "ins v3.d[1], x13\n\t"
        "fmla v22.4s, v4.4s, v1.s[0]\n\t"
        "add %[b], %[b], #48\n\t"
        "fmla v25.4s, v4.4s, v1.s[1]\n\t"
        "fmla v28.4s, v4.4s, v1.s[2]\n\t"
        "fmla v31.4s, v4.4s, v1.s[3]\n\t"
        "3:\n\t"
        "st1 {v8.4s, v9.4s, v10.4s}, [%[c]], #48\n\t"
        "st1 {v11.4s, v12.4s, v13.4s}, [%[c]], #48\n\t"
        "st1 {v14.4s, v15.4s, v16.4s}, [%[c]], #48\n\t"
        "st1 {v17.4s, v18.4s, v19.4s}, [%[c]], #48\n\t"
        "st1 {v20.4s, v21.4s, v22.4s}, [%[c]], #48\n\t"
        "st1 {v23.4s, v24.4s, v25.4s}, [%[c]], #48\n\t"
        "st1 {v26.4s, v27.4s, v28.4s}, [%[c]], #48\n\t"
        "st1 {v29.4s, v30.4s, v31.4s}, [%[c]], #48\n\t"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(nk4), [c] "+r"(c)
        :
        : "memory", "cc", "x9", "x10", "x11", "x12", "x13", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

/* ======================================================================================== dispatch =========== */
static int all_f16(mbpi_graph *g, mbpi_op *op)
{
    for (int j = 0; j < op->nin; j++) if (DT(op->in[j]) != DT_F16) return 0;
    for (int j = 0; j < op->nout; j++) if (DT(op->out[j]) != DT_F16) return 0;
    return 1;
}
static int float_io(mbpi_graph *g, mbpi_op *op)   /* every operand fp32 or binary16 */
{
    for (int j = 0; j < op->nin; j++) if (DT(op->in[j]) != DT_F16 && DT(op->in[j]) != DT_F32) return 0;
    for (int j = 0; j < op->nout; j++) if (DT(op->out[j]) != DT_F16 && DT(op->out[j]) != DT_F32) return 0;
    return 1;
}

/* ======================================================================= binary16 FMLA GEMM (--neon-h16) ====== */
/* linear with binary16 activations, weights and output (the fp16 plans, ModelBlaster's _f16 contract as kern_f16.c on
 * the K3). Opt-in (--neon-h16 0, the default, keeps the fp32 sgemm path above, unchanged). Weights packed at load
 * time into panels of HN = 16 columns, [panel][k][16] binary16; activations read row-major in place, 8 k per load and
 * one by-element FMLA per lane; tiles of up to 8 rows x 16 columns (16 accumulators).
 *   --neon-h16 1  fp16 accumulation: FMLA .8h, 16 MAC per instruction
 *   --neon-h16 2  fp16 FMLA over k blocks of --neon-hkb (default 32; multiple of 8), each block's sums added in fp32
 *   --neon-h16 3  fp32 accumulation: operands widened in registers, FMLA .4s (the reference's arithmetic up to order)
 * Bias added in fp32, one RNE rounding to binary16 at the store. Units: n panels (x 8-row groups when there are few
 * panels) over mbpi_parallel; one dispatch per linear, no packing of activations. */
int k3_neon_h16 = 0, k3_neon_hkb = 0;
#define HN 16
typedef struct {
    __fp16 *bp; float *bias; int64_t N, Np, K, kb; int mode;
    int nsib, sib[3];         /* k3_neon_fuse: later linears on the same input computed in this op's dispatch */
    int post;                 /* k3_neon_fuse: index of a fused consumer (gelu-type LUT op or residual add), -1 none */
    const uint16_t *lut;      /* fused LUT op: y = lut[f16(acc + bias)] */
    int relu;                 /* vq-offload: fused relu, y = maxnm(f16(acc + bias), 0) (= the reference's x > 0 ? x : 0) */
} hlin_t;
typedef struct { const __fp16 *a; __fp16 *y; const hlin_t *L; int64_t M, mg, nmg; const __fp16 *res; } hlin_run_t;

static int hlin_prepare(mbpi_graph *g, mbpi_op *op)
{
    /* mode: --neon-h16, else the environment's NEON_H16 at prepare time (per plan, e.g. a walker models file env line) */
    const char *e = getenv("NEON_H16"), *ekb = getenv("NEON_HKB");
    const int mode = k3_neon_h16 ? k3_neon_h16 : e ? atoi(e) : 0;
    if (mode < 1 || mode > 3 || !all_f16(g, op) || !op->wp[0] || !(P(K3_IP_WF16) & 1)) return 0;
    hlin_t *L = calloc(1, sizeof *L);
    L->mode = mode;
    L->post = -1;
    const int kb = k3_neon_hkb > 0 ? k3_neon_hkb : ekb ? atoi(ekb) : 32;
    L->kb = kb >= 8 ? kb / 8 * 8 : 8;
    L->K = P(1); L->N = P(2); L->Np = rup(L->N, HN);
    const uint16_t *W = op->wp[0];
    uint16_t *bp = amalloc((size_t)(L->Np * L->K) * 2);
    for (int64_t p = 0; p < L->Np / HN; p++)
        for (int64_t k = 0; k < L->K; k++)
            for (int j = 0; j < HN; j++) {
                const int64_t n = p * HN + j;
                bp[(p * L->K + k) * HN + j] = n < L->N ? W[n * L->K + k] : 0;
            }
    L->bp = (__fp16 *)bp;
    const float *b = wf(op, 1);
    L->bias = amalloc((size_t)L->Np * 4);
    for (int64_t n = 0; n < L->Np; n++) L->bias[n] = b && n < L->N ? b[n] : 0.0f;
    op->prep.wpack = L;
    return 1;
}

/* fp16 accumulation over k in [k0, k1): c[2r + j] += A[r][k] * B[k][8j .. 8j + 7]. The accumulators live in local
 * variables for the whole k loop (an array indexed through the caller's pointer was stored back after every lane step) */
#define HACC(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
/* by-element FMLA: gcc (13) turns vfmaq_laneq_f16 into DUP + FMLA and spills; the asm keeps FMLA by element (the
 * indexed register in v0-v15) in gcc builds (the board-native walker builds compile this file with gcc). Same bytes. */
#if defined(__clang__)
#define HFMA(c, b, a, L) c = vfmaq_laneq_f16(c, b, a, L)
#define FFMA(c, b, a, L) c = vfmaq_laneq_f32(c, b, a, L)
#else
#define HFMA(c, b, a, L) __asm__("fmla %0.8h, %1.8h, %2.h[" #L "]" : "+w"(c) : "w"(b), "x"(a))
#define FFMA(c, b, a, L) __asm__("fmla %0.4s, %1.4s, %2.s[" #L "]" : "+w"(c) : "w"(b), "w"(a))
#endif
static inline __attribute__((always_inline)) void hk16(const __fp16 *a, int64_t lda, const __fp16 *b, int64_t k0,
                                                       int64_t k1, float16x8_t *c, const int R)
{
    const float16x8_t z = vdupq_n_f16(0);
#define HDECL(r) float16x8_t c##r##0 = (r) < R ? c[2 * (r)] : z, c##r##1 = (r) < R ? c[2 * (r) + 1] : z;
    HACC(HDECL)
#undef HDECL
    int64_t k = k0;
    for (; k + 8 <= k1; k += 8) {
#define HLDA(r) const float16x8_t a##r = (r) < R ? vld1q_f16(a + (r) * lda + k) : z;
        HACC(HLDA)
#undef HLDA
        const __fp16 *bk = b + k * HN;
#if !defined(__clang__)
        if (R == 8) {                       /* gcc: each 4-row half of the 8 x 8 k block as one asm statement */
            float16x8_t t0, t1;
            __asm__(
                "ldp %q8, %q9, [%14, #0]\n\t"
                "fmla %0.8h, %8.8h, %10.h[0]\n\t"
                "fmla %1.8h, %9.8h, %10.h[0]\n\t"
                "fmla %2.8h, %8.8h, %11.h[0]\n\t"
                "fmla %3.8h, %9.8h, %11.h[0]\n\t"
                "fmla %4.8h, %8.8h, %12.h[0]\n\t"
                "fmla %5.8h, %9.8h, %12.h[0]\n\t"
                "fmla %6.8h, %8.8h, %13.h[0]\n\t"
                "fmla %7.8h, %9.8h, %13.h[0]\n\t"
                "ldp %q8, %q9, [%14, #32]\n\t"
                "fmla %0.8h, %8.8h, %10.h[1]\n\t"
                "fmla %1.8h, %9.8h, %10.h[1]\n\t"
                "fmla %2.8h, %8.8h, %11.h[1]\n\t"
                "fmla %3.8h, %9.8h, %11.h[1]\n\t"
                "fmla %4.8h, %8.8h, %12.h[1]\n\t"
                "fmla %5.8h, %9.8h, %12.h[1]\n\t"
                "fmla %6.8h, %8.8h, %13.h[1]\n\t"
                "fmla %7.8h, %9.8h, %13.h[1]\n\t"
                "ldp %q8, %q9, [%14, #64]\n\t"
                "fmla %0.8h, %8.8h, %10.h[2]\n\t"
                "fmla %1.8h, %9.8h, %10.h[2]\n\t"
                "fmla %2.8h, %8.8h, %11.h[2]\n\t"
                "fmla %3.8h, %9.8h, %11.h[2]\n\t"
                "fmla %4.8h, %8.8h, %12.h[2]\n\t"
                "fmla %5.8h, %9.8h, %12.h[2]\n\t"
                "fmla %6.8h, %8.8h, %13.h[2]\n\t"
                "fmla %7.8h, %9.8h, %13.h[2]\n\t"
                "ldp %q8, %q9, [%14, #96]\n\t"
                "fmla %0.8h, %8.8h, %10.h[3]\n\t"
                "fmla %1.8h, %9.8h, %10.h[3]\n\t"
                "fmla %2.8h, %8.8h, %11.h[3]\n\t"
                "fmla %3.8h, %9.8h, %11.h[3]\n\t"
                "fmla %4.8h, %8.8h, %12.h[3]\n\t"
                "fmla %5.8h, %9.8h, %12.h[3]\n\t"
                "fmla %6.8h, %8.8h, %13.h[3]\n\t"
                "fmla %7.8h, %9.8h, %13.h[3]\n\t"
                "ldp %q8, %q9, [%14, #128]\n\t"
                "fmla %0.8h, %8.8h, %10.h[4]\n\t"
                "fmla %1.8h, %9.8h, %10.h[4]\n\t"
                "fmla %2.8h, %8.8h, %11.h[4]\n\t"
                "fmla %3.8h, %9.8h, %11.h[4]\n\t"
                "fmla %4.8h, %8.8h, %12.h[4]\n\t"
                "fmla %5.8h, %9.8h, %12.h[4]\n\t"
                "fmla %6.8h, %8.8h, %13.h[4]\n\t"
                "fmla %7.8h, %9.8h, %13.h[4]\n\t"
                "ldp %q8, %q9, [%14, #160]\n\t"
                "fmla %0.8h, %8.8h, %10.h[5]\n\t"
                "fmla %1.8h, %9.8h, %10.h[5]\n\t"
                "fmla %2.8h, %8.8h, %11.h[5]\n\t"
                "fmla %3.8h, %9.8h, %11.h[5]\n\t"
                "fmla %4.8h, %8.8h, %12.h[5]\n\t"
                "fmla %5.8h, %9.8h, %12.h[5]\n\t"
                "fmla %6.8h, %8.8h, %13.h[5]\n\t"
                "fmla %7.8h, %9.8h, %13.h[5]\n\t"
                "ldp %q8, %q9, [%14, #192]\n\t"
                "fmla %0.8h, %8.8h, %10.h[6]\n\t"
                "fmla %1.8h, %9.8h, %10.h[6]\n\t"
                "fmla %2.8h, %8.8h, %11.h[6]\n\t"
                "fmla %3.8h, %9.8h, %11.h[6]\n\t"
                "fmla %4.8h, %8.8h, %12.h[6]\n\t"
                "fmla %5.8h, %9.8h, %12.h[6]\n\t"
                "fmla %6.8h, %8.8h, %13.h[6]\n\t"
                "fmla %7.8h, %9.8h, %13.h[6]\n\t"
                "ldp %q8, %q9, [%14, #224]\n\t"
                "fmla %0.8h, %8.8h, %10.h[7]\n\t"
                "fmla %1.8h, %9.8h, %10.h[7]\n\t"
                "fmla %2.8h, %8.8h, %11.h[7]\n\t"
                "fmla %3.8h, %9.8h, %11.h[7]\n\t"
                "fmla %4.8h, %8.8h, %12.h[7]\n\t"
                "fmla %5.8h, %9.8h, %12.h[7]\n\t"
                "fmla %6.8h, %8.8h, %13.h[7]\n\t"
                "fmla %7.8h, %9.8h, %13.h[7]\n\t"
                : "+w"(c00), "+w"(c01), "+w"(c10), "+w"(c11), "+w"(c20), "+w"(c21), "+w"(c30), "+w"(c31), "=&w"(t0), "=&w"(t1)
                : "x"(a0), "x"(a1), "x"(a2), "x"(a3), "r"(bk)
                : "memory");
            __asm__(
                "ldp %q8, %q9, [%14, #0]\n\t"
                "fmla %0.8h, %8.8h, %10.h[0]\n\t"
                "fmla %1.8h, %9.8h, %10.h[0]\n\t"
                "fmla %2.8h, %8.8h, %11.h[0]\n\t"
                "fmla %3.8h, %9.8h, %11.h[0]\n\t"
                "fmla %4.8h, %8.8h, %12.h[0]\n\t"
                "fmla %5.8h, %9.8h, %12.h[0]\n\t"
                "fmla %6.8h, %8.8h, %13.h[0]\n\t"
                "fmla %7.8h, %9.8h, %13.h[0]\n\t"
                "ldp %q8, %q9, [%14, #32]\n\t"
                "fmla %0.8h, %8.8h, %10.h[1]\n\t"
                "fmla %1.8h, %9.8h, %10.h[1]\n\t"
                "fmla %2.8h, %8.8h, %11.h[1]\n\t"
                "fmla %3.8h, %9.8h, %11.h[1]\n\t"
                "fmla %4.8h, %8.8h, %12.h[1]\n\t"
                "fmla %5.8h, %9.8h, %12.h[1]\n\t"
                "fmla %6.8h, %8.8h, %13.h[1]\n\t"
                "fmla %7.8h, %9.8h, %13.h[1]\n\t"
                "ldp %q8, %q9, [%14, #64]\n\t"
                "fmla %0.8h, %8.8h, %10.h[2]\n\t"
                "fmla %1.8h, %9.8h, %10.h[2]\n\t"
                "fmla %2.8h, %8.8h, %11.h[2]\n\t"
                "fmla %3.8h, %9.8h, %11.h[2]\n\t"
                "fmla %4.8h, %8.8h, %12.h[2]\n\t"
                "fmla %5.8h, %9.8h, %12.h[2]\n\t"
                "fmla %6.8h, %8.8h, %13.h[2]\n\t"
                "fmla %7.8h, %9.8h, %13.h[2]\n\t"
                "ldp %q8, %q9, [%14, #96]\n\t"
                "fmla %0.8h, %8.8h, %10.h[3]\n\t"
                "fmla %1.8h, %9.8h, %10.h[3]\n\t"
                "fmla %2.8h, %8.8h, %11.h[3]\n\t"
                "fmla %3.8h, %9.8h, %11.h[3]\n\t"
                "fmla %4.8h, %8.8h, %12.h[3]\n\t"
                "fmla %5.8h, %9.8h, %12.h[3]\n\t"
                "fmla %6.8h, %8.8h, %13.h[3]\n\t"
                "fmla %7.8h, %9.8h, %13.h[3]\n\t"
                "ldp %q8, %q9, [%14, #128]\n\t"
                "fmla %0.8h, %8.8h, %10.h[4]\n\t"
                "fmla %1.8h, %9.8h, %10.h[4]\n\t"
                "fmla %2.8h, %8.8h, %11.h[4]\n\t"
                "fmla %3.8h, %9.8h, %11.h[4]\n\t"
                "fmla %4.8h, %8.8h, %12.h[4]\n\t"
                "fmla %5.8h, %9.8h, %12.h[4]\n\t"
                "fmla %6.8h, %8.8h, %13.h[4]\n\t"
                "fmla %7.8h, %9.8h, %13.h[4]\n\t"
                "ldp %q8, %q9, [%14, #160]\n\t"
                "fmla %0.8h, %8.8h, %10.h[5]\n\t"
                "fmla %1.8h, %9.8h, %10.h[5]\n\t"
                "fmla %2.8h, %8.8h, %11.h[5]\n\t"
                "fmla %3.8h, %9.8h, %11.h[5]\n\t"
                "fmla %4.8h, %8.8h, %12.h[5]\n\t"
                "fmla %5.8h, %9.8h, %12.h[5]\n\t"
                "fmla %6.8h, %8.8h, %13.h[5]\n\t"
                "fmla %7.8h, %9.8h, %13.h[5]\n\t"
                "ldp %q8, %q9, [%14, #192]\n\t"
                "fmla %0.8h, %8.8h, %10.h[6]\n\t"
                "fmla %1.8h, %9.8h, %10.h[6]\n\t"
                "fmla %2.8h, %8.8h, %11.h[6]\n\t"
                "fmla %3.8h, %9.8h, %11.h[6]\n\t"
                "fmla %4.8h, %8.8h, %12.h[6]\n\t"
                "fmla %5.8h, %9.8h, %12.h[6]\n\t"
                "fmla %6.8h, %8.8h, %13.h[6]\n\t"
                "fmla %7.8h, %9.8h, %13.h[6]\n\t"
                "ldp %q8, %q9, [%14, #224]\n\t"
                "fmla %0.8h, %8.8h, %10.h[7]\n\t"
                "fmla %1.8h, %9.8h, %10.h[7]\n\t"
                "fmla %2.8h, %8.8h, %11.h[7]\n\t"
                "fmla %3.8h, %9.8h, %11.h[7]\n\t"
                "fmla %4.8h, %8.8h, %12.h[7]\n\t"
                "fmla %5.8h, %9.8h, %12.h[7]\n\t"
                "fmla %6.8h, %8.8h, %13.h[7]\n\t"
                "fmla %7.8h, %9.8h, %13.h[7]\n\t"
                : "+w"(c40), "+w"(c41), "+w"(c50), "+w"(c51), "+w"(c60), "+w"(c61), "+w"(c70), "+w"(c71), "=&w"(t0), "=&w"(t1)
                : "x"(a4), "x"(a5), "x"(a6), "x"(a7), "r"(bk)
                : "memory");
            continue;
        }
#endif
#define HROW(r, L)                                                                                                         if ((r) < R) { HFMA(c##r##0, b0, a##r, L); HFMA(c##r##1, b1, a##r, L); }
#define HSTEP(L)                                                                                                           {                                                                                                                          const float16x8_t b0 = vld1q_f16(bk + (L) * HN), b1 = vld1q_f16(bk + (L) * HN + 8);                                 HROW(0, L) HROW(1, L) HROW(2, L) HROW(3, L) HROW(4, L) HROW(5, L) HROW(6, L) HROW(7, L)                           }
        HSTEP(0) HSTEP(1) HSTEP(2) HSTEP(3) HSTEP(4) HSTEP(5) HSTEP(6) HSTEP(7)
#undef HSTEP
#undef HROW
    }
    for (; k < k1; k++) {
        const float16x8_t b0 = vld1q_f16(b + k * HN), b1 = vld1q_f16(b + k * HN + 8);
#define HTAIL(r) if ((r) < R) { const __fp16 x = a[(r) * lda + k]; c##r##0 = vfmaq_n_f16(c##r##0, b0, x); c##r##1 = vfmaq_n_f16(c##r##1, b1, x); }
        HACC(HTAIL)
#undef HTAIL
    }
#define HOUT(r) if ((r) < R) { c[2 * (r)] = c##r##0; c[2 * (r) + 1] = c##r##1; }
    HACC(HOUT)
#undef HOUT
}
#undef HACC

/* fp32 accumulation over all k: c[4r + j] += A[r][k] * B[k][4j .. 4j + 3], R <= 4 (local accumulators as hk16) */
#define FACC(X) X(0) X(1) X(2) X(3)
static inline __attribute__((always_inline)) void hk32(const __fp16 *a, int64_t lda, const __fp16 *b, int64_t K,
                                                       float32x4_t *c, const int R)
{
    const float32x4_t z = vdupq_n_f32(0.0f);
#define FDECL(r) float32x4_t c##r##0 = z, c##r##1 = z, c##r##2 = z, c##r##3 = z;
    FACC(FDECL)
#undef FDECL
#define FROW(r, A, L)                                                                                                      if ((r) < R) {                                                                                                             FFMA(c##r##0, b0, A, L); FFMA(c##r##1, b1, A, L);                           FFMA(c##r##2, b2, A, L); FFMA(c##r##3, b3, A, L);                       }
#define FB(kk)                                                                                                             const float16x8_t h0 = vld1q_f16(b + (kk) * HN), h1 = vld1q_f16(b + (kk) * HN + 8);                                 const float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h0)), b1 = vcvt_high_f32_f16(h0),                                                     b2 = vcvt_f32_f16(vget_low_f16(h1)), b3 = vcvt_high_f32_f16(h1);
    int64_t k = 0;
    for (; k + 4 <= K; k += 4) {
#define FLDA(r) const float32x4_t a##r = (r) < R ? vcvt_f32_f16(vld1_f16(a + (r) * lda + k)) : z;
        FACC(FLDA)
#undef FLDA
#define FSTEP(L) { FB(k + (L)) FROW(0, a0, L) FROW(1, a1, L) FROW(2, a2, L) FROW(3, a3, L) }
        FSTEP(0) FSTEP(1) FSTEP(2) FSTEP(3)
#undef FSTEP
    }
    for (; k < K; k++) {
        FB(k)
#define FT(r) const float32x4_t t##r = vdupq_n_f32((r) < R ? (float)a[(r) * lda + k] : 0.0f);
        FACC(FT)
#undef FT
        FROW(0, t0, 0) FROW(1, t1, 0) FROW(2, t2, 0) FROW(3, t3, 0)
    }
#undef FB
#undef FROW
#define FOUT(r) if ((r) < R) { c[4 * (r)] = c##r##0; c[4 * (r) + 1] = c##r##1; c[4 * (r) + 2] = c##r##2; c[4 * (r) + 3] = c##r##3; }
    FACC(FOUT)
#undef FOUT
}
#undef FACC

/* store R rows x nn columns: t = f16(s + bias) (one RNE narrowing); fused consumers: y = lut[t] (binary16 unary op) or
 * y = f16(t + res) (residual add: fp32 add, one RNE narrowing), the bytes of the unfused op pair */
static inline void hstore(const hlin_run_t *c, const float *s, int64_t m0, int R, int64_t n0)
{
    const int64_t N = c->L->N, nn = N - n0 < HN ? N - n0 : HN;
    const float *bias = c->L->bias + n0;
    const uint16_t *T = c->L->lut;
    for (int r = 0; r < R; r++) {
        __fp16 *y = c->y + (m0 + r) * N + n0;
        const __fp16 *res = c->res ? c->res + (m0 + r) * N + n0 : NULL;
        const float *t = s + r * HN;
        if (nn == HN && !T) {
            for (int j = 0; j < HN; j += 4) {
                float16x4_t h = vcvt_f16_f32(vaddq_f32(vld1q_f32(t + j), vld1q_f32(bias + j)));
                if (c->L->relu) h = vmaxnm_f16(h, vdup_n_f16(0));
                if (res) h = vcvt_f16_f32(vaddq_f32(vcvt_f32_f16(h), vcvt_f32_f16(vld1_f16(res + j))));
                vst1_f16(y + j, h);
            }
            continue;
        }
        if (nn == HN && !res) {                  /* LUT epilogue: vector narrowing, table lookups */
            uint16_t hb[HN] __attribute__((aligned(16)));
            uint16_t *yu = (uint16_t *)y;
            for (int j = 0; j < HN; j += 4)
                vst1_u16(hb + j, vreinterpret_u16_f16(vcvt_f16_f32(vaddq_f32(vld1q_f32(t + j), vld1q_f32(bias + j)))));
            for (int j = 0; j < HN; j += 4) { yu[j] = T[hb[j]]; yu[j + 1] = T[hb[j + 1]]; yu[j + 2] = T[hb[j + 2]]; yu[j + 3] = T[hb[j + 3]]; }
            continue;
        }
        for (int64_t j = 0; j < nn; j++) {
            __fp16 h = (__fp16)(t[j] + bias[j]);
            if (T) { uint16_t u; memcpy(&u, &h, 2); u = T[u]; memcpy(&h, &u, 2); }
            if (c->L->relu) h = (float)h > 0 ? h : (__fp16)0.0f;
            if (res) h = (__fp16)((float)h + (float)res[j]);
            y[j] = h;
        }
    }
}

static inline __attribute__((always_inline)) void htile(const hlin_run_t *c, int64_t m0, int64_t p, const int R)
{
    const hlin_t *L = c->L;
    const int64_t K = L->K;
    const __fp16 *a = c->a + m0 * K, *b = L->bp + p * K * HN;
    float s[8 * HN] __attribute__((aligned(64)));
    if (L->mode == 3) {
        for (int r0 = 0; r0 < R; r0 += 4) {
            const int r4 = R - r0 < 4 ? R - r0 : 4;
            float32x4_t acc[16];
            for (int i = 0; i < 16; i++) acc[i] = vdupq_n_f32(0.0f);
            switch (r4) {
            case 4: hk32(a + r0 * K, K, b, K, acc, 4); break;
            case 3: hk32(a + r0 * K, K, b, K, acc, 3); break;
            case 2: hk32(a + r0 * K, K, b, K, acc, 2); break;
            default: hk32(a + r0 * K, K, b, K, acc, 1); break;
            }
            for (int r = 0; r < r4; r++)
                for (int j = 0; j < 4; j++) vst1q_f32(s + (r0 + r) * HN + 4 * j, acc[4 * r + j]);
        }
        hstore(c, s, m0, R, p * HN);
        return;
    }
    float16x8_t acc[16];
    if (L->mode == 1) {
        for (int i = 0; i < 2 * R; i++) acc[i] = vdupq_n_f16(0);
        hk16(a, K, b, 0, K, acc, R);
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 2; j++) {
                vst1q_f32(s + r * HN + 8 * j, vcvt_f32_f16(vget_low_f16(acc[2 * r + j])));
                vst1q_f32(s + r * HN + 8 * j + 4, vcvt_high_f32_f16(acc[2 * r + j]));
            }
        hstore(c, s, m0, R, p * HN);
        return;
    }
    const int64_t kb = L->kb;
    for (int i = 0; i < R * HN; i++) s[i] = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kb) {
        for (int i = 0; i < 2 * R; i++) acc[i] = vdupq_n_f16(0);
        hk16(a, K, b, k0, k0 + kb < K ? k0 + kb : K, acc, R);
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 2; j++) {
                float *t = s + r * HN + 8 * j;
                vst1q_f32(t, vaddq_f32(vld1q_f32(t), vcvt_f32_f16(vget_low_f16(acc[2 * r + j]))));
                vst1q_f32(t + 4, vaddq_f32(vld1q_f32(t + 4), vcvt_high_f32_f16(acc[2 * r + j])));
            }
    }
    hstore(c, s, m0, R, p * HN);
}

static void htile_any(const hlin_run_t *c, int64_t m0, int64_t p, int R)
{
    switch (R) {
    case 8: htile(c, m0, p, 8); break;
    case 7: htile(c, m0, p, 7); break;
    case 6: htile(c, m0, p, 6); break;
    case 5: htile(c, m0, p, 5); break;
    case 4: htile(c, m0, p, 4); break;
    case 3: htile(c, m0, p, 3); break;
    case 2: htile(c, m0, p, 2); break;
    default: htile(c, m0, p, 1); break;
    }
}

/* one dispatch for a linear and its fused siblings: units = (n panel of sub j, row group of mg rows); pfx = first
 * panel of each sub */
typedef struct { hlin_run_t s[4]; int ns; int64_t pfx[5], mg, nmg; } hlin_multi_t;
static void hlin_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hlin_multi_t *h = vc;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t pg = u / h->nmg;
        int j = 0;
        while (pg >= h->pfx[j + 1]) j++;
        const hlin_run_t *c = &h->s[j];
        const int64_t p = pg - h->pfx[j], g0 = (u % h->nmg) * h->mg, g1 = g0 + h->mg < c->M ? g0 + h->mg : c->M;
        for (int64_t m0 = g0; m0 < g1; m0 += 8) htile_any(c, m0, p, g1 - m0 < 8 ? (int)(g1 - m0) : 8);
    }
}

static void hlin_sub(mbpi_graph *g, mbpi_op *op, hlin_run_t *c)
{
    const hlin_t *L = op->prep.wpack;
    *c = (hlin_run_t){IN(0), OUT(0), L, P(0), 0, 0, NULL};
    if (L->post >= 0) {                          /* fused consumer: its output, its rows (rowinv may keep more) */
        const mbpi_op *q = &g->ops[L->post];
        c->y = mbpi_ptr(g, q->out[0]);
        const int64_t qm = (q->ip[0] + L->N - 1) / L->N;
        if (qm > c->M) c->M = qm;
        if (q->kind == K_ADD) c->res = mbpi_ptr(g, q->in[0] == op->out[0] ? q->in[1] : q->in[0]);
    }
}

static void hlin_run(mbpi_graph *g, mbpi_op *op)
{
    const hlin_t *L = op->prep.wpack;
    hlin_multi_t h;
    h.ns = 1 + L->nsib;
    hlin_sub(g, op, &h.s[0]);
    for (int j = 0; j < L->nsib; j++) hlin_sub(g, &g->ops[L->sib[j]], &h.s[1 + j]);
    int64_t M = 0, work = 0;
    h.pfx[0] = 0;
    for (int j = 0; j < h.ns; j++) {
        const hlin_t *Lj = h.s[j].L;
        if (h.s[j].M > M) M = h.s[j].M;
        h.pfx[j + 1] = h.pfx[j] + (h.s[j].M > 0 ? Lj->Np / HN : 0);
        work += h.s[j].M * Lj->Np * Lj->K;
    }
    if (M <= 0) return;
    const int nw = mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : mbpi_pool_size();
    const int64_t np = h.pfx[h.ns];
    /* split rows into 8-row groups only while there are fewer than 2 units per worker */
    h.mg = M; h.nmg = 1;
    while (np * h.nmg < 2 * nw && h.mg > 8) { h.mg = rup((h.mg + 1) / 2, 8); h.nmg = (M + h.mg - 1) / h.mg; }
    par(np * h.nmg, work, hlin_range, &h, 1);
}

/* vq-offload: conv2d (N = 1, groups 1) and conv_transpose2d (stride == kernel, no padding) on the --neon-h16 GEMM: the
 * conv is a linear over pixels (im2col rows, K = IC KH KW; transposed conv: K = IC, N = OC KH KW), y = f16(s + bias)
 * rounded once as hlin, then a layout pass (transpose / pixel scatter, exact copies). Same mode as the linears; off with
 * NEON_NOHCONV=1. CLIPSeg decoder: conv2d 0.57 ms and conv_transpose2d 0.38 + 0.52 ms per prompt on the fp32 path. */
typedef struct { hlin_t L; int t; } hconv_t;
static hconv_t *hconv_pack(int mode, const uint16_t *W, int64_t K, int64_t N, int64_t sn, int64_t sk, const float *bias, int64_t bdiv)
{
    hconv_t *H = calloc(1, sizeof *H);
    hlin_t *L = &H->L;
    const char *ekb = getenv("NEON_HKB");
    const int kb = k3_neon_hkb > 0 ? k3_neon_hkb : ekb ? atoi(ekb) : 32;
    L->mode = mode; L->post = -1; L->kb = kb >= 8 ? kb / 8 * 8 : 8;
    L->K = K; L->N = N; L->Np = rup(N, HN);
    uint16_t *bp = amalloc((size_t)(L->Np * K) * 2);
    for (int64_t p = 0; p < L->Np / HN; p++)
        for (int64_t k = 0; k < K; k++)
            for (int j = 0; j < HN; j++) {
                const int64_t n = p * HN + j;
                bp[(p * K + k) * HN + j] = n < N ? W[n * sn + k * sk] : 0;
            }
    L->bp = (__fp16 *)bp;
    L->bias = amalloc((size_t)L->Np * 4);
    for (int64_t n = 0; n < L->Np; n++) L->bias[n] = bias && n < N ? bias[n / bdiv] : 0.0f;
    return H;
}
static int hconv_prepare(mbpi_graph *g, mbpi_op *op)
{
    const char *e = getenv("NEON_H16");
    const int mode = k3_neon_h16 ? k3_neon_h16 : e ? atoi(e) : 0;
    if (mode < 1 || mode > 3 || getenv("NEON_NOHCONV") || !all_f16(g, op) || !op->wp[0] || !(P(K3_IP_WF16) & 1) || P(0) != 1) return 0;
    const int64_t IC = P(1), OC = P(4), KH = P(7), KW = P(8);
    hconv_t *H;
    if (op->kind == K_CONV2D) {
        if (P(15) > 1) return 0;                        /* groups */
        H = hconv_pack(mode, op->wp[0], IC * KH * KW, OC, IC * KH * KW, 1, wf(op, 1), 1);
        H->t = 0;
    } else {
        if (P(15) != 1 || P(9) != KH || P(10) != KW || P(11) || P(12) || P(13) != 1 || P(14) != 1 || P(5) != P(2) * KH ||
            P(6) != P(3) * KW) return 0;
        H = hconv_pack(mode, op->wp[0], IC, OC * KH * KW, 1, OC * KH * KW, wf(op, 1), KH * KW);
        H->t = 1;
    }
    op->prep.wpack = H;
    return 1;
}
typedef struct { mbpi_graph *g; mbpi_op *op; __fp16 *col, *yt; } hconvc_t;
static void hcol_range(void *vc, int64_t p0, int64_t p1, int wid)      /* im2col rows (pixel-major) / x^T rows */
{
    (void)wid;
    hconvc_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IC = P(1), IH = P(2), IW = P(3), OW = P(6), KH = P(7), KW = P(8), SH = P(9), SW = P(10), PH = P(11),
                  PW = P(12), DH = P(13), DW = P(14);
    const __fp16 *x = IN(0);
    const hconv_t *H = op->prep.wpack;
    const int64_t K = H->L.K;
    for (int64_t p = p0; p < p1; p++) {
        __fp16 *r = c->col + p * K;
        if (H->t) { for (int64_t ic = 0; ic < IC; ic++) r[ic] = x[ic * IH * IW + p]; continue; }
        const int64_t oh = p / OW, ow = p % OW;
        for (int64_t ic = 0; ic < IC; ic++)
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = ow * SW - PW + kw * DW;
                    r[(ic * KH + kh) * KW + kw] = ih >= 0 && ih < IH && iw >= 0 && iw < IW ? x[(ic * IH + ih) * IW + iw] : (__fp16)0.0f;
                }
            }
    }
}
static void hlay_range(void *vc, int64_t r0, int64_t r1, int wid)      /* yt [P][N] -> NCHW output */
{
    (void)wid;
    hconvc_t *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const hconv_t *H = op->prep.wpack;
    const int64_t IH = P(2), IW = P(3), OH = P(5), OW = P(6), KH = P(7), KW = P(8), N = H->L.N;
    __fp16 *y = OUT(0);
    for (int64_t r = r0; r < r1; r++) {                 /* r = output row (oc, oh) */
        const int64_t oc = r / OH, oh = r % OH;
        __fp16 *yr = y + (oc * OH + oh) * OW;
        if (!H->t) { for (int64_t ow = 0; ow < OW; ow++) yr[ow] = c->yt[(oh * OW + ow) * N + oc]; continue; }
        const int64_t ih = oh / KH, kh = oh % KH;
        for (int64_t ow = 0; ow < OW; ow++) yr[ow] = c->yt[(ih * IW + ow / KW) * N + (oc * KH + kh) * KW + ow % KW];
        (void)IH;
    }
}
static void hconv_run(mbpi_graph *g, mbpi_op *op)
{
    const hconv_t *H = op->prep.wpack;
    const int64_t PP = H->t ? P(2) * P(3) : P(5) * P(6);
    hconvc_t c = {g, op, amalloc((size_t)(PP * H->L.K) * 2 + 64), amalloc((size_t)(PP * H->L.N) * 2 + 64)};
    par(PP, PP * H->L.K, hcol_range, &c, 8);
    hlin_multi_t h;
    h.ns = 1;
    h.s[0] = (hlin_run_t){c.col, c.yt, &H->L, PP, 0, 0, NULL};
    h.pfx[0] = 0; h.pfx[1] = H->L.Np / HN;
    const int nw = mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : mbpi_pool_size();
    h.mg = PP; h.nmg = 1;
    while (h.pfx[1] * h.nmg < 2 * nw && h.mg > 8) { h.mg = rup((h.mg + 1) / 2, 8); h.nmg = (PP + h.mg - 1) / h.mg; }
    par(h.pfx[1] * h.nmg, PP * H->L.Np * H->L.K, hlin_range, &h, 1);
    par(P(4) * P(5), P(4) * P(5) * P(6), hlay_range, &c, 4);
    free(c.col); free(c.yt);
}

static int lut_kind(int k) { return k == K_SIGMOID || k == K_SILU || k == K_GELU || k == K_GELU_EXACT || k == K_TANH || k == K_SOFTPLUS || k == K_EWISE1; }
static int producer(mbpi_graph *g, int t)
{
    for (int i = g->n_ops - 1; i >= 0; i--)
        for (int j = 0; j < g->ops[i].nout; j++) if (g->ops[i].out[j] == t) return i;
    return -1;
}
/* --neon-h16 linears: the next op, when it is the only reader of the linear's output and is a binary16 LUT op of the
 * same shape or a residual add whose other operand exists before the linear, is computed in the linear's store
 * (impl 2, nfused = 1: rowinv analyses it as a row op). Layer norms of such graphs: parallel rows, no per-call malloc. */
static int hlin_fuse(mbpi_graph *g)
{
    int nf = 0, h = 0;
    for (int i = 0; i < g->n_ops; i++) h |= g->ops[i].kind == K_LINEAR && g->ops[i].impl == 5 && g->ops[i].prep.wpack;
    if (!h) return 0;
    for (int i = 0; i < g->n_ops; i++)
        if (g->ops[i].kind == K_LAYER_NORM && g->ops[i].impl == 5 && !g->ops[i].prep.wpack) g->ops[i].prep.wpack = (void *)1;
    for (int i = 0; i < g->n_ops; i++)
        if (g->ops[i].impl == 3 && g->ops[i].prep.wpack) {
            attn_d *a = g->ops[i].prep.wpack;
            a->small = a->mode == 1 && a->M <= ASM && a->N <= ASM && a->D <= ASM && a->DV <= ASM && getenv("NEON_ASMALL") == NULL;
        }
    if (k3_check_on) return 0;
    for (int i = 0; i + 1 < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i], *q = &g->ops[i + 1];
        if (op->kind != K_LINEAR || op->impl != 5 || !op->prep.wpack) continue;
        hlin_t *L = op->prep.wpack;
        const int t = op->out[0];
        const int64_t MN = op->ip[0] * L->N;
        if (q->impl != 5 || q->nout != 1 || n_readers(g, t) != 1 || g->t[q->out[0]].kind != TK_BUF || g->t[q->out[0]].dtype != DT_F16) continue;
        if (g->t[q->out[0]].nelem != MN || overlap(g, q->out[0], op->in[0])) continue;
        if (lut_kind(q->kind) && q->in[0] == t && q->prep.wpack && (q->kind == K_EWISE1 ? q->ip[1] : q->ip[0]) == MN) {
            if (q->kind == K_EWISE1) continue;            /* ip[0] is the opcode: rowinv does not shorten it */
            L->lut = q->prep.wpack;
        } else if (q->kind == K_RELU && q->in[0] == t && q->ip[0] == MN && !getenv("NEON_NORELUFUSE")) {
            L->relu = 1;                                  /* vq-offload: relu in the store (exact) */
        } else if (q->kind == K_ADD && q->ip[0] == MN && (q->in[0] == t) != (q->in[1] == t)) {
            const int r = q->in[0] == t ? q->in[1] : q->in[0];
            if (g->t[r].nelem != MN || g->t[r].dtype != DT_F16 || producer(g, r) >= i || overlap(g, q->out[0], r)) continue;
        } else continue;
        L->post = i + 1;
        q->impl = 2;
        q->nfused = 1;
        nf++;
    }
    /* siblings: up to 3 more linears right after, on the same input with the same rows, K and mode, run in this op's
     * dispatch (impl 2, nfused = 1) */
    for (int i = 0; i < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i];
        if (op->kind != K_LINEAR || op->impl != 5 || !op->prep.wpack) continue;
        hlin_t *L = op->prep.wpack;
        for (int j = i + 1; j < g->n_ops && L->nsib < 3; j++) {
            mbpi_op *q = &g->ops[j];
            if (q->impl == 2) continue;               /* an epilogue-fused consumer of an earlier sibling */
            if (q->kind != K_LINEAR || q->impl != 5 || !q->prep.wpack || q->in[0] != op->in[0] || q->ip[0] != op->ip[0] ||
                q->ip[1] != op->ip[1] || ((hlin_t *)q->prep.wpack)->mode != L->mode || ((hlin_t *)q->prep.wpack)->kb != L->kb)
                break;
            int bad = 0;                              /* no sibling reads what an earlier member (or its consumer) writes */
            for (int e = 0; e <= L->nsib; e++) {
                const mbpi_op *m = e ? &g->ops[L->sib[e - 1]] : op;
                const hlin_t *Lm = m->prep.wpack;
                bad |= overlap(g, m->out[0], q->in[0]) || (Lm->post >= 0 && overlap(g, g->ops[Lm->post].out[0], q->in[0]));
            }
            if (bad) break;
            L->sib[L->nsib++] = j;
            q->impl = 2;
            q->nfused = 1;
            nf++;
        }
        i += L->nsib;
    }
    return nf;
}

/* rowinv.c hook: rows of these binary16 kernels are independent and computed with the same code at any row count, so
 * the DDPM loop may shorten them to their variant rows (byte-identical). Only in graphs whose linears run on the
 * --neon-h16 kernels (the default fp16 / int8 paths keep their rowinv plan). */
int k3_f16_rowwise(mbpi_graph *g, mbpi_op *op)
{
    int h = 0;
    for (int i = 0; i < g->n_ops && !h; i++) h = g->ops[i].kind == K_LINEAR && g->ops[i].impl == 5 && g->ops[i].prep.wpack;
    if (!h) return 0;
    switch (op->kind) {
    case K_LINEAR: return op->prep.wpack != NULL;
    case K_LAYER_NORM: case K_ADD: case K_MUL: case K_MUL_SCALAR: case K_RELU: return 1;
    case K_SIGMOID: case K_SILU: case K_GELU: case K_GELU_EXACT: case K_TANH: case K_SOFTPLUS: return op->prep.wpack != NULL;
    default: return 0;
    }
}

static int neon_prepare(mbpi_graph *g, mbpi_op *op)
{
    switch (op->kind) {
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8:
        return op->wp[0] && op->wp[2] && gemm_prepare(g, op);
    case K_QUANTIZE_ROWS_S8:
        if (DT(op->out[0]) != DT_I8 || (DT(op->in[0]) != DT_F32 && DT(op->in[0]) != DT_F16)) return 0;
        op->prep.wpack = const_ones(g, op->in[1]) ? (void *)1 : NULL;
        return 1;
    case K_IM2COL:
        return DT(op->in[0]) == DT(op->out[0]);
    case K_STRIDED_COPY:
        return DT(op->in[0]) == DT(op->out[0]);
    case K_CAST:
        return float_io(g, op);
    case K_RELU: case K_ADD: case K_MUL: case K_MUL_SCALAR:
        return float_io(g, op);
    case K_EWISE_SCALAR:
        return float_io(g, op) && ((P(0) >= 0 && P(0) <= 5) || P(0) == 8 || P(0) == 9);
    case K_EWISE2:
        return float_io(g, op) && P(0) >= 0 && P(0) <= 6;
    case K_SIGMOID: case K_SILU: case K_GELU: case K_GELU_EXACT: case K_TANH: case K_SOFTPLUS:
        if (op->f16 && k3_neon_lut && all_f16(g, op)) { op->prep.wpack = (void *)lut_get(op->kind, -1, 0, 0); return 1; }
        return !op->f16;
    case K_EWISE1:
        if (!ew1_known((int)P(0))) return 0;
        if (op->f16 && k3_neon_lut && all_f16(g, op)) { op->prep.wpack = (void *)lut_get(K_EWISE1, (int)P(0), (float)op->fp[0], (float)op->fp[1]); return 1; }
        return !op->f16;
    case K_SOFTMAX: case K_LAYER_NORM: case K_RMS_NORM: case K_ROPE_HALF: case K_SILU_MUL:
        return float_io(g, op);
    case K_MAXPOOL2D:
        return float_io(g, op) && P(14) == 1;
    case K_BMM_STRIDED: case K_MATMUL:
        return float_io(g, op);
    case K_SDPA: return float_io(g, op) && (P(3) == 0 || P(3) == P(1));     /* vq-ports: Skv != S -> reference */
    case K_LINEAR:
        if (hlin_prepare(g, op)) return 2;
        return float_io(g, op) && op->wp[0];
    case K_CONV2D:
        if (hconv_prepare(g, op)) return 2;
        return float_io(g, op) && op->wp[0];
    case K_CONV_T2D:
        if (hconv_prepare(g, op)) return 2;
        return float_io(g, op) && op->wp[0] && P(15) == 1;
    default:
        return 0;
    }
}

static void neon_run(mbpi_graph *g, mbpi_op *op)
{
    opctx c = {g, op, op->prep.wpack};
    switch (op->kind) {
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: gemm_run(g, op); break;
    case K_QUANTIZE_ROWS_S8: par(P(0), P(0) * P(1), quant_range, &c, 4); break;
    case K_IM2COL: par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6), im2col_range, &c, 16); break;
    case K_STRIDED_COPY: {
        const int64_t *d = op->ip + 1, R = d[0] * d[1] * d[2] * d[3] * d[4];
        par(R, R * d[5], scopy_range, &c, R > 4096 ? 64 : 1);
        break;
    }
    case K_CAST: par(P(0), P(0), cast_range, &c, 8192); break;
    case K_RELU: case K_ADD: case K_MUL: case K_MUL_SCALAR: par(P(0), P(0), vec_range, &c, 8192); break;
    case K_EWISE_SCALAR: par(P(1), P(1), vec_range, &c, 8192); break;
    case K_EWISE2: {
        const int64_t *d = op->ip + 1, R = d[0] * d[1] * d[2] * d[3] * d[4];
        par(R, R * d[5], ew2_range, &c, R > 4096 ? 64 : 1);
        break;
    }
    case K_SIGMOID: case K_SILU: case K_GELU: case K_GELU_EXACT: case K_TANH: case K_SOFTPLUS: case K_EWISE1: {
        const int64_t n = op->kind == K_EWISE1 ? P(1) : P(0);
        if (op->f16) par(n, n, lut_range, &c, 8192);
        else par(n, n * 16, unary32_range, &c, 1024);
        break;
    }
    case K_SOFTMAX: par(P(0), P(0) * P(1) * 4, softmax_range, &c, 1); break;
    case K_LAYER_NORM: case K_RMS_NORM:
        /* marked norms (--neon-h16 graphs): rows over the pool from 8 rows of 256 */
        par(P(0), P(0) * P(1) * (op->prep.wpack == (void *)1 ? 16 : 2), norm_range, &c, 1);
        break;
    case K_ROPE_HALF: par(P(0), P(0) * P(1) * P(2) * 2, rope_range, &c, 1); break;
    case K_SILU_MUL: par(P(0), P(0) * 4, silumul_range, &c, 4096); break;
    case K_MAXPOOL2D: par(P(4) * P(5), P(4) * P(5) * P(0) * P(1) * P(6) * P(7), maxpool_range, &c, 1); break;
    case K_BMM_STRIDED: bmm_run(g, op); break;
    case K_MATMUL: matmul_run(g, op); break;
    case K_SDPA: sdpa_run(g, op); break;
    case K_LINEAR: if (op->prep.wpack) hlin_run(g, op); else linear_run(g, op); break;
    case K_CONV2D: if (op->prep.wpack) hconv_run(g, op); else conv_run(g, op); break;
    case K_CONV_T2D: if (op->prep.wpack) hconv_run(g, op); else convt_run(g, op); break;
    default: mbpi_ref_run(g, op); break;
    }
}

int k3_opt_prepare(mbpi_graph *g, mbpi_op *op) { return neon_prepare(g, op) ? 1 : 0; }
void k3_opt_run(mbpi_graph *g, mbpi_op *op) { neon_run(g, op); }
int k3_f16_prepare(mbpi_graph *g, mbpi_op *op) { return neon_prepare(g, op); }
void k3_f16_run(mbpi_graph *g, mbpi_op *op) { neon_run(g, op); }
/* kinds whose NEON kernel is byte-identical to the reference (checked by --check under impl 5) */
int k3_f16_exact_kind(int kind)
{
    switch (kind) {
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: case K_QUANTIZE_ROWS_S8: case K_IM2COL:
    case K_STRIDED_COPY: case K_CAST: case K_RELU: case K_ADD: case K_MUL: case K_MUL_SCALAR: case K_EWISE_SCALAR:
    case K_EWISE2: case K_ROPE_HALF: case K_MAXPOOL2D: case K_LAYER_NORM:
        return 1;
    case K_GELU: case K_GELU_EXACT: case K_SIGMOID: case K_SILU: case K_TANH: case K_SOFTPLUS: case K_EWISE1:
        return k3_neon_lut;
    default: return 0;
    }
}
