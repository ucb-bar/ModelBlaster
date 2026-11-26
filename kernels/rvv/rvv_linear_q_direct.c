/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: octo-numerics. linear_q on RVV: the int16 x int8 (and int8 x int8) dot products are
 * vectorised over K with widening multiply-accumulate into int32 lanes (each lane sums at most
 * MBQ_KCHUNK/VL products, |product| < 2^22, so no lane can overflow), every chunk reduced with
 * vwredsum into int64. Integer sums are exact in any order, so acc equals the reference's; the
 * requantise is the reference's scalar double code. Unit-stride vector loads only. */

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

#include <riscv_vector.h>
#define MBQ_KCHUNK 4096

static int64_t mbq_dot_rvv(const void *x, int xb, long xo, const void *w, int wb, long wo, int K) {
    if (!((xb == 16 || xb == 8) && wb == 8)) return mbq_dot(x, xb, xo, w, wb, wo, K);
    const int8_t *b = (const int8_t *)w + wo;
    int64_t total = 0;
    for (int k0 = 0; k0 < K; k0 += MBQ_KCHUNK) {
        const int kn = (K - k0) < MBQ_KCHUNK ? (K - k0) : MBQ_KCHUNK;
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);
        for (int k = 0; k < kn; ) {
            size_t vl = __riscv_vsetvl_e16m2(kn - k);
            vint16m2_t wv = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b + k0 + k, vl), vl);
            vint16m2_t xv;
            if (xb == 16) xv = __riscv_vle16_v_i16m2((const int16_t *)x + xo + k0 + k, vl);
            else xv = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1((const int8_t *)x + xo + k0 + k, vl), vl);
            acc = __riscv_vwmacc_vv_i32m4_tu(acc, xv, wv, vl);
            k += (int)vl;
        }
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t r = __riscv_vwredsum_vs_i32m4_i64m1(acc, z, vlmax);
        total += __riscv_vmv_x_s_i64m1_i64(r);
    }
    return total;
}

void kernel_linear_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int M, int K, int N, int relu) {
    for (int r = 0; r < M; r++) {
        for (int n = 0; n < N; n++) {
            int64_t acc = mbq_dot_rvv(x, xb, (long)r * K, w, wb, (long)n * K, K);
            if (bias) acc += bias[n];
            mbq_st(y, (long)r * N + n, yb, mbq_rq((double)acc * mult[n]), relu);
        }
    }
}
