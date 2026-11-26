/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: octo-numerics. linear_q on RVV, REDUCTION-FREE (no vredsum / vmv.x.s: that per-output
 * K-reduction form hangs Saturn on the dual-rocket-saturn-gemmini-fixed3 FireSim bitstream, see
 * octo-func 5bbe687). Weights are transposed once per call into a static [K][N] workspace; per
 * row the outputs are vectorised over N: acc32 += x[k] * w[k][n..] (vwmacc.vx, int16 x int16 ->
 * int32; |product| < 2^22, drained every MBQ_KDRAIN k into int64 lanes with vwadd.wv, so no lane
 * overflows), int64 lanes stored with vse64, scalar double requant exactly as the reference.
 * Integer sums: bit-identical to the reference. Shapes over the workspace or with int16 weights
 * use the scalar reference loop. */

#ifndef MBQ_HELPERS_DEFINED
#define MBQ_HELPERS_DEFINED
#include <stdint.h>
#include <math.h>
static inline int32_t mbq_ld(const void *p, long i, int b) {
    return b == 16 ? (int32_t)((const int16_t *)p)[i] : (int32_t)((const int8_t *)p)[i];
}
static inline void mbq_st(void *p, long i, int b, int64_t v, int relu) {
    const int64_t lo = relu ? 0 : (b == 16 ? -32768 : -128);
    const int64_t hi = b == 16 ? 32767 : 127;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    if (b == 16) ((int16_t *)p)[i] = (int16_t)v; else ((int8_t *)p)[i] = (int8_t)v;
}
static inline double mbq_rha(double t) { return t >= 0.0 ? floor(t + 0.5) : ceil(t - 0.5); }
static inline int64_t mbq_rq(double t) { return (int64_t)mbq_rha(t); }
/* Exact integer dot product of K contiguous elements; the branch on widths is hoisted out of the
 * inner loop (integer sums: the result does not depend on loop structure). */
static inline int64_t mbq_dot(const void *x, int xb, long xo, const void *w, int wb, long wo, int K) {
    int64_t acc = 0;
    if (xb == 16 && wb == 8) {
        const int16_t *a = (const int16_t *)x + xo; const int8_t *b = (const int8_t *)w + wo;
        for (int k = 0; k < K; k++) acc += (int32_t)a[k] * (int32_t)b[k];
    } else if (xb == 8 && wb == 8) {
        const int8_t *a = (const int8_t *)x + xo; const int8_t *b = (const int8_t *)w + wo;
        for (int k = 0; k < K; k++) acc += (int32_t)a[k] * (int32_t)b[k];
    } else if (xb == 16 && wb == 16) {
        const int16_t *a = (const int16_t *)x + xo; const int16_t *b = (const int16_t *)w + wo;
        for (int k = 0; k < K; k++) acc += (int64_t)a[k] * (int64_t)b[k];
    } else {
        const int8_t *a = (const int8_t *)x + xo; const int16_t *b = (const int16_t *)w + wo;
        for (int k = 0; k < K; k++) acc += (int32_t)a[k] * (int32_t)b[k];
    }
    return acc;
}
#endif

#include <stddef.h>
#include <riscv_vector.h>
#define MBQ_LIN_WS (2u << 20)
#define MBQ_KDRAIN 256
static int8_t mbq_lin_wt[MBQ_LIN_WS];
static int64_t mbq_lin_acc[4096];

void kernel_linear_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int M, int K, int N, int relu) {
    if (wb != 8 || (size_t)K * (size_t)N > MBQ_LIN_WS || N > 4096) {
        for (int r = 0; r < M; r++)
            for (int n = 0; n < N; n++) {
                int64_t acc = mbq_dot(x, xb, (long)r * K, w, wb, (long)n * K, K);
                if (bias) acc += bias[n];
                mbq_st(y, (long)r * N + n, yb, mbq_rq((double)acc * mult[n]), relu);
            }
        return;
    }
    const int8_t *wp = (const int8_t *)w;
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            mbq_lin_wt[(size_t)k * N + n] = wp[(size_t)n * K + k];
    long *acc64 = (long *)(void *)mbq_lin_acc;          /* Zephyr int64_t is long long */
    for (int r = 0; r < M; r++) {
        for (int n0 = 0; n0 < N; ) {
            size_t vl = __riscv_vsetvl_e32m2(N - n0);
            vint64m4_t a64 = __riscv_vmv_v_x_i64m4(0, vl);
            vint32m2_t a32 = __riscv_vmv_v_x_i32m2(0, vl);
            for (int k = 0; k < K; k++) {
                const int32_t xv = mbq_ld(x, (long)r * K + k, xb);
                vint16m1_t wv = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(mbq_lin_wt + (size_t)k * N + n0, vl), vl);
                a32 = __riscv_vwmacc_vx_i32m2(a32, (int16_t)xv, wv, vl);
                if ((k & (MBQ_KDRAIN - 1)) == MBQ_KDRAIN - 1) {
                    a64 = __riscv_vwadd_wv_i64m4(a64, a32, vl);
                    a32 = __riscv_vmv_v_x_i32m2(0, vl);
                }
            }
            a64 = __riscv_vwadd_wv_i64m4(a64, a32, vl);
            __riscv_vse64_v_i64m4(acc64 + n0, a64, vl);
            n0 += (int)vl;
        }
        for (int n = 0; n < N; n++) {
            int64_t acc = mbq_lin_acc[n];
            if (bias) acc += bias[n];
            mbq_st(y, (long)r * N + n, yb, mbq_rq((double)acc * mult[n]), relu);
        }
    }
}
