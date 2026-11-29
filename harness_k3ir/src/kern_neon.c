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
 * fp32-storage transcendental ops.
 * Threads: k3_parallel (k3ir.c pool or the k3mm team of the calling thread). */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3ir.h"

#define IN(i) k3_ptr(g, op->in[i])
#define OUT(i) k3_ptr(g, op->out[i])
#define P(i) (op->ip[i])
#define DT(id) (g->t[id].dtype)

int k3_par_min = 32768;
int k3_neon_gemm_cfg = 0;          /* --neon-gemm bits (timing probes, outputs wrong): 1 skip the epilogue, 2 skip the A pack */
int k3_neon_f16math = 0;           /* --f16-math 1: fp16 FMLA attention / bmm (opt-in numerics) */
int k3_neon_lut = 1;               /* --neon-lut 0: vector math instead of binary16 tables (exactness off) */
int k3_neon_mc = 0, k3_neon_nc = 0; /* --neon-mc / --neon-nc: m / n panels per GEMM unit (0 auto) */
extern int k3_check_on;

typedef struct { k3_graph *g; k3_op *op; void *x; } opctx;

static void *amalloc(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 64)) { fprintf(stderr, "k3ir neon: out of memory (%zu)\n", n); exit(5); }
    return p;
}

static void par(int64_t n, int64_t work, k3_range_fn fn, void *ctx, int64_t grain)
{
    if (work < k3_par_min || n < 2 || k3_pool_size() == 1) fn(ctx, 0, n, 0);
    else k3_parallel(n, grain < 1 ? 1 : grain, fn, ctx);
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
static const float *wf(k3_op *op, int j)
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
    float *rs32;             /* row scales widened (binary16 row_scale tensors) */
    int64_t rscap;
    int ci_ones;             /* fused quantize: column scales are a const tensor of ones */
    int qop, iop;            /* fused producers (k3_neon_fuse): quantize_rows_s8 / im2col op index, -1 none */
    float *rsq;              /* fused quantize: row scales computed in the pack phase */
    int64_t rsqcap;
} gemm_t;

static int64_t rup(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

static int gemm_prepare(k3_graph *g, k3_op *op)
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

typedef struct {
    k3_graph *g;
    k3_op *op;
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
    k3_graph *g = c->g;
    const gemm_t *G = c->G;
    const k3_op *q = &g->ops[G->qop];
    const int64_t K = G->K, Kp = G->Kp, M = c->M;
    const int xh = DT(q->in[0]) == DT_F16;
    const size_t xs = xh ? 2 : 4;
    const void *X = k3_ptr(g, q->in[0]);
    float *ci = G->ci_ones ? NULL : amalloc((size_t)K * 4), *v = amalloc((size_t)K * 4 + 64);
    uint8_t *gb = G->iop >= 0 ? amalloc((size_t)K * xs + 64) : NULL;
    int8_t *rows = amalloc((size_t)MR * Kp);
    if (ci) widen(ci, k3_ptr(g, q->in[1]), DT(q->in[1]) == DT_F16, K);
    const int sh = DT(q->out[1]) == DT_F16;
    const k3_op *io = G->iop >= 0 ? &g->ops[G->iop] : NULL;
    for (int64_t p = p0; p < p1; p++) {
        const int8_t *rp[MR];
        for (int r = 0; r < MR; r++) {
            const int64_t m = p * MR + r;
            rp[r] = NULL;
            if (m >= M) continue;
            const void *src = (const uint8_t *)X + m * K * xs;
            if (io) {                              /* the im2col row, gathered in the source's dtype */
                const k3_op *op = io;
                const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                              PH = P(9), PW = P(10), DH = P(11), DW = P(12), oh = m / OW, ow = m % OW;
                const uint8_t *x = k3_ptr(g, op->in[0]);
                uint8_t *d = gb;
                if (P(13) == 1) {
                    for (int64_t kh = 0; kh < KH; kh++) {
                        const int64_t ih = oh * SH - PH + kh * DH;
                        for (int64_t kw = 0; kw < KW; kw++, d += IC * xs) {
                            const int64_t iw = ow * SW - PW + kw * DW;
                            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + (ih * IW + iw) * IC * xs, IC * xs);
                            else memset(d, 0, IC * xs);
                        }
                    }
                } else {
                    for (int64_t ic = 0; ic < IC; ic++)
                        for (int64_t kh = 0; kh < KH; kh++) {
                            const int64_t ih = oh * SH - PH + kh * DH;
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
            stx1(k3_ptr(g, q->out[1]), sh, m, s);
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

static void epilogue(gemm_run_t *c, const int32_t *t, int64_t m0, int64_t n0)
{
    const gemm_t *G = c->G;
    const int64_t mr = c->M - m0 < MR ? c->M - m0 : MR, N = G->N, nr = N - n0 < NR ? N - n0 : NR;
    for (int64_t r = 0; r < mr; r++) {
        const int64_t m = m0 + r;
        const double rsd = (double)c->rs[m];
        for (int64_t j = 0; j < nr; j += 4) {
            const int64_t n = n0 + j;
            const int32x4_t acc = vld1q_s32(t + r * NR + j);
            const float64x2_t s0 = vmulq_n_f64(vld1q_f64(G->wsd + n), rsd), s1 = vmulq_n_f64(vld1q_f64(G->wsd + n + 2), rsd);
            const float64x2_t p0 = vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(acc))), s0);
            const float64x2_t p1 = vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(acc)), s1);
            float32x4_t y = vcvt_high_f32_f64(vcvt_f32_f64(p0), p1);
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

static void gemm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    gemm_run_t *c = vc;
    const gemm_t *G = c->G;
    const int64_t nk4 = G->Kp / 4;
    int32_t t[MR * NR] __attribute__((aligned(64)));
    for (int64_t u = u0; u < u1; u++) {
        const int64_t mu = u % c->nmu, nu = u / c->nmu;
        const int64_t mp0 = mu * c->mcp, mp1 = mp0 + c->mcp < c->mP ? mp0 + c->mcp : c->mP;
        const int64_t np0 = nu * c->ncp, np1 = np0 + c->ncp < c->nP ? np0 + c->ncp : c->nP;
        for (int64_t mp = mp0; mp < mp1; mp++) {
            const int8_t *a = G->ap + mp * MR * G->Kp;
            for (int64_t np = np0; np < np1; np++) {
                kern_8x12(a, G->bp + np * NR * G->Kp, nk4, t);
                if (!(k3_neon_gemm_cfg & 1)) epilogue(c, t, mp * MR, np * NR);
            }
        }
    }
}

static void gemm_run(k3_graph *g, k3_op *op)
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
    const int nw = k3_cur_team ? k3mm_team_size(k3_cur_team) : k3_pool_size();
    if (k3_neon_gemm_cfg & 2) {}
    else if (G->qop >= 0) par(c.mP, M * G->Kp * 16, fqpack_range, &c, 1);
    else par(c.mP, M * G->Kp * 4, apack_range, &c, 1);
    /* units: n chunks of panels that stay in L2 (<= 160 KB of weights), m chunks of up to 8 panels; at least 3 units
     * per worker when the shape allows */
    int64_t ncp = k3_neon_nc > 0 ? k3_neon_nc : 163840 / (NR * G->Kp);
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
    const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8), PH = P(9),
                  PW = P(10), DH = P(11), DW = P(12), KK = IC * KH * KW;
    const size_t es = k3_esz(DT(op->in[0]));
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
    const int ah = DT(op->in[0]) == DT_F16;
    const void *a = IN(0);
    void *b = OUT(0);
    if (DT(op->in[0]) == DT(op->out[0])) {
        const size_t es = k3_esz(DT(op->in[0]));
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
    const size_t es = k3_esz(DT(op->in[0]));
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
    const int64_t K = P(1);
    const int xh = DT(op->in[0]) == DT_F16, yh = DT(op->out[0]) == DT_F16;
    const void *X = IN(0);
    void *Y = OUT(0);
    const float eps = (float)op->fp[0];
    const float *ga = op->kind == K_LAYER_NORM ? wf(op, 0) : NULL, *be = op->kind == K_LAYER_NORM ? wf(op, 1) : NULL;
    float *b = amalloc((size_t)K * 4 + 64);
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
    free(b);
}

/* rope_half (exact: same fp32 ops) */
static void rope_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
/* whole GEMM on the calling thread (bpack: K x Np floats; apack: K x 8) */
static void sgemm_serial(const sg_t *s, float *apack, float *bpack)
{
    const int64_t Np = rup(s->N, NR);
    float t[MR * NR] __attribute__((aligned(64)));
    for (int64_t n0 = 0; n0 < Np; n0 += NR) sg_packB(s, n0, bpack + n0 * s->K);
    for (int64_t m0 = 0; m0 < s->M; m0 += MR) {
        sg_packA(s, m0, apack);
        for (int64_t n0 = 0; n0 < Np; n0 += NR) {
            sk_8x12(apack, bpack + n0 * s->K, s->K, t);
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
            sk_8x12(ap, c->bpack + n0 * s->K, s->K, t);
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
typedef struct { k3_graph *g; k3_op *op; } bmmc_t;
static void bmm_one(k3_graph *g, k3_op *op, int64_t x, int64_t y, int serial, float *ap, float *bp)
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
    k3_graph *g = c->g;
    k3_op *op = c->op;
    const int64_t B1 = P(1), K = P(3), N = P(4);
    float *ap = amalloc((size_t)K * MR * 4), *bp = amalloc((size_t)K * rup(N, NR) * 4);
    for (int64_t b = b0; b < b1; b++) bmm_one(g, op, b / B1, b % B1, 1, ap, bp);
    free(ap);
    free(bp);
}
static void bmm_run(k3_graph *g, k3_op *op)
{
    const int64_t B0 = P(0), B1 = P(1), M = P(2), K = P(3), N = P(4);
    /* zero the output first (the reference memsets p[20] elements: strided outputs may leave gaps) */
    memset(OUT(0), 0, (size_t)P(20) * k3_esz(DT(op->out[0])));
    const int nw = k3_cur_team ? k3mm_team_size(k3_cur_team) : k3_pool_size();
    bmmc_t c = {g, op};
    if (B0 * B1 >= 2 * nw || M < 4 * MR) par(B0 * B1, B0 * B1 * M * N * K, bmm_range, &c, 1);
    else
        for (int64_t x = 0; x < B0; x++)
            for (int64_t y = 0; y < B1; y++) bmm_one(g, op, x, y, 0, NULL, NULL);
}

static void matmul_run(k3_graph *g, k3_op *op)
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
static void linear_run(k3_graph *g, k3_op *op)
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
typedef struct { k3_graph *g; k3_op *op; float *col; const void *x; } convc_t;
static void convcol_range(void *vc, int64_t l0, int64_t l1, int wid)
{
    (void)wid;
    convc_t *c = vc;
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
static void conv_run(k3_graph *g, k3_op *op)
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
typedef struct { k3_graph *g; k3_op *op; float *col; int64_t n; } convt_t;
static void col2im_range(void *vc, int64_t o0, int64_t o1, int wid)
{
    (void)wid;
    convt_t *c = vc;
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
static void convt_run(k3_graph *g, k3_op *op)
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
        par(OC, OC * P(5) * P(6) * 4, col2im_range, &c, 1);
    }
    free(c.col);
}

/* sdpa: per (head, 8-row query block): S = Q K^T * scale (fp32 GEMM), softmax (vector exp), O = P V / sum */
typedef struct { k3_graph *g; k3_op *op; } sdpac_t;
static void sdpa_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    sdpac_t *c = vc;
    k3_graph *g = c->g;
    k3_op *op = c->op;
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
            for (int64_t n0 = 0; n0 < rup(S, NR); n0 += NR) { sk_8x12(ap, kp + n0 * D, D, t); sg_store(&s1, t, m0, n0); }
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
            for (int64_t n0 = 0; n0 < rup(D, NR); n0 += NR) { sk_8x12(ap, vp + n0 * S, S, t); sg_store(&s2, t, m0, n0); }
        }
        for (int64_t i = 0; i < qn; i++)
            for (int64_t d = 0; d < D; d++) stx1(OUT(0), yh, (b * S + q0 + i) * D + d, ob[i * D + d] / sums[i]);
    }
    free(sc); free(ap); free(kp); free(vp); free(ob);
}
static void sdpa_run(k3_graph *g, k3_op *op)
{
    const int64_t BH = P(0), S = P(1), D = P(2);
    sdpac_t c = {g, op};
    par(BH * ((S + 31) / 32), BH * S * S * D, sdpa_range, &c, (S + 31) / 32 > 4 ? 2 : 1);
}


/* ======================================================================================== graph fusion ======= */
static int const_ones(k3_graph *g, int t)
{
    const k3_tensor *x = &g->t[t];
    if (x->kind != TK_CONST) return 0;
    for (int64_t i = 0; i < x->nelem; i++)
        if (ldx1(x->data, x->dtype == DT_F16, i) != 1.0f) return 0;
    return 1;
}
/* im2col -> quantize_rows_s8 -> int8 GEMM chains (consecutive ops, single consumers, no aliasing of the GEMM outputs
 * with what the fused pack phase reads): the GEMM's pack phase produces the quantised rows; the producers are skipped
 * (impl 2) unless --check runs (then they still run and are checked, and the GEMM's fused result is checked against
 * the reference GEMM on their outputs). */
static int n_readers(k3_graph *g, int t)
{
    int n = 0;
    for (int i = 0; i < g->n_ops; i++)
        for (int j = 0; j < g->ops[i].nin; j++) n += g->ops[i].in[j] == t;
    for (int j = 0; j < g->n_out; j++) n += g->outputs[j] == t;
    return n;
}
static int overlap(k3_graph *g, int a, int b)
{
    const uint8_t *pa = g->t[a].data, *pb = g->t[b].data;
    const size_t na = (size_t)g->t[a].nelem * k3_esz(g->t[a].dtype), nb = (size_t)g->t[b].nelem * k3_esz(g->t[b].dtype);
    return pa < pb + nb && pb < pa + na;
}
int k3_neon_fuse_mode = 1;           /* --neon-fuse 0: off */
int k3_neon_fuse(k3_graph *g)
{
    int nf = 0;
    if (!k3_neon_fuse_mode) return 0;
    for (int i = 1; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i], *q = &g->ops[i - 1];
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
            k3_op *c = &g->ops[i - 2];
            if (c->kind == K_IM2COL && c->impl && c->out[0] == q->in[0] && n_readers(g, c->out[0]) == 1 && c->ip[3] * c->ip[4] == op->ip[0]) {
                int bad2 = 0;
                for (int j = 0; j < op->nout; j++) bad2 |= overlap(g, op->out[j], c->in[0]);
                if (!bad2) { G->iop = i - 2; if (!k3_check_on) { c->impl = 2; c->nfused = 1; } }
            }
        }
    }
    return nf;
}

/* ======================================================================================== dispatch =========== */
static int all_f16(k3_graph *g, k3_op *op)
{
    for (int j = 0; j < op->nin; j++) if (DT(op->in[j]) != DT_F16) return 0;
    for (int j = 0; j < op->nout; j++) if (DT(op->out[j]) != DT_F16) return 0;
    return 1;
}
static int float_io(k3_graph *g, k3_op *op)   /* every operand fp32 or binary16 */
{
    for (int j = 0; j < op->nin; j++) if (DT(op->in[j]) != DT_F16 && DT(op->in[j]) != DT_F32) return 0;
    for (int j = 0; j < op->nout; j++) if (DT(op->out[j]) != DT_F16 && DT(op->out[j]) != DT_F32) return 0;
    return 1;
}

static int neon_prepare(k3_graph *g, k3_op *op)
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
    case K_BMM_STRIDED: case K_MATMUL: case K_SDPA:
        return float_io(g, op);
    case K_LINEAR:
        return float_io(g, op) && op->wp[0];
    case K_CONV2D:
        return float_io(g, op) && op->wp[0];
    case K_CONV_T2D:
        return float_io(g, op) && op->wp[0] && P(15) == 1;
    default:
        return 0;
    }
}

static void neon_run(k3_graph *g, k3_op *op)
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
    case K_LAYER_NORM: case K_RMS_NORM: par(P(0), P(0) * P(1) * 2, norm_range, &c, 1); break;
    case K_ROPE_HALF: par(P(0), P(0) * P(1) * P(2) * 2, rope_range, &c, 1); break;
    case K_SILU_MUL: par(P(0), P(0) * 4, silumul_range, &c, 4096); break;
    case K_MAXPOOL2D: par(P(4) * P(5), P(4) * P(5) * P(0) * P(1) * P(6) * P(7), maxpool_range, &c, 1); break;
    case K_BMM_STRIDED: bmm_run(g, op); break;
    case K_MATMUL: matmul_run(g, op); break;
    case K_SDPA: sdpa_run(g, op); break;
    case K_LINEAR: linear_run(g, op); break;
    case K_CONV2D: conv_run(g, op); break;
    case K_CONV_T2D: convt_run(g, op); break;
    default: k3_ref_run(g, op); break;
    }
}

int k3_opt_prepare(k3_graph *g, k3_op *op) { return neon_prepare(g, op) ? 1 : 0; }
void k3_opt_run(k3_graph *g, k3_op *op) { neon_run(g, op); }
int k3_f16_prepare(k3_graph *g, k3_op *op) { return neon_prepare(g, op); }
void k3_f16_run(k3_graph *g, k3_op *op) { neon_run(g, op); }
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
