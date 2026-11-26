/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: octo-numerics. attn_q on RVV, REDUCTION-FREE (no vredsum / vmv.x.s; see linear_q). Per
 * head, K is transposed into a static [Dk][N] int32 workspace; the logits of a query row are
 * vectorised over the keys (vwmacc.vx int32 -> int64 lanes, stored with vse64), and the P.V
 * accumulation over the value dimension (one vwmacc.vx per key, int64 lanes). Logits, exp tables,
 * rounding and the final division are the reference's scalar double code. Integer sums are exact
 * in any order, so every output equals the reference's. */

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
#ifndef MBQ_ATTN_NMAX
#define MBQ_ATTN_NMAX 4096
#endif
static int64_t mbq_attn_z[MBQ_ATTN_NMAX];
static int64_t mbq_attn_p[MBQ_ATTN_NMAX];
static int64_t mbq_attn_o[MBQ_ATTN_NMAX];

static inline vint32m2_t mbq_ld32(const void *p, int b, long o, size_t vl) {
    if (b == 16) return __riscv_vsext_vf2_i32m2(__riscv_vle16_v_i16m1((const int16_t *)p + o, vl), vl);
    return __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2((const int8_t *)p + o, vl), vl);
}
#define MBQ_ATTN_KT (1u << 18)
static int32_t mbq_attn_kt[MBQ_ATTN_KT];

void kernel_attn_q(const void *q, int qb, const void *k, int kb, const void *v, int vb,
                   const int8_t *mask, const double *eh, const double *el, void *y, int yb,
                   int B, int M, int N, int Dk, int Dv, double c1, double c2, double mv) {
    if (N > MBQ_ATTN_NMAX || Dv > MBQ_ATTN_NMAX || (size_t)N * Dk > MBQ_ATTN_KT) { for (;;) {} }
    long *zl = (long *)(void *)mbq_attn_z;
    for (int b = 0; b < B; b++) {
      for (int j = 0; j < N; j++)
        for (int d = 0; d < Dk; d++)
          mbq_attn_kt[(size_t)d * N + j] = mbq_ld(k, ((long)b * N + j) * Dk + d, kb);
      for (int i = 0; i < M; i++) {
        const long qo = ((long)b * M + i) * Dk;
        for (int j0 = 0; j0 < N; ) {           /* raw integer logits a_j -> mbq_attn_z */
            size_t vl = __riscv_vsetvl_e32m2(N - j0);
            vint64m4_t acc = __riscv_vmv_v_x_i64m4(0, vl);
            for (int d = 0; d < Dk; d++)
                acc = __riscv_vwmacc_vx_i64m4(acc, mbq_ld(q, qo + d, qb),
                                              __riscv_vle32_v_i32m2(mbq_attn_kt + (size_t)d * N + j0, vl), vl);
            __riscv_vse64_v_i64m4(zl + j0, acc, vl);
            j0 += (int)vl;
        }
        int64_t zmax = INT64_MIN;
        for (int j = 0; j < N; j++) {
            const int64_t a = mbq_attn_z[j];
            const double t1 = (double)a * c1;
            const double t2 = (double)mask[(long)i * N + j] * c2;
            const double t3 = t1 + t2;
            const int64_t z = mbq_rq(t3 * 256.0);
            mbq_attn_z[j] = z;
            if (z > zmax) zmax = z;
        }
        int64_t P = 0;
        for (int j = 0; j < N; j++) {
            const int64_t dd = zmax - mbq_attn_z[j];
            const double e = dd > 65535 ? 0.0 : eh[dd >> 8] * el[dd & 255];
            mbq_attn_p[j] = mbq_rq(e * 32767.0);
            P += mbq_attn_p[j];
        }
        for (int d0 = 0; d0 < Dv; ) {
            size_t vl = __riscv_vsetvl_e32m2(Dv - d0);
            vint64m4_t acc = __riscv_vmv_v_x_i64m4(0, vl);
            for (int j = 0; j < N; j++) {
                const int64_t pj = mbq_attn_p[j];
                if (pj == 0) continue;
                acc = __riscv_vwmacc_vx_i64m4(acc, (int32_t)pj, mbq_ld32(v, vb, ((long)b * N + j) * Dv + d0, vl), vl);
            }
            __riscv_vse64_v_i64m4((long *)(void *)(mbq_attn_o + d0), acc, vl);  /* Zephyr int64_t is long long */
            d0 += (int)vl;
        }
        for (int d = 0; d < Dv; d++) {
            const double t = (double)mbq_attn_o[d] * mv;
            mbq_st(y, ((long)b * M + i) * Dv + d, yb, mbq_rq(t / (double)P), 0);
        }
      }
    }
}
