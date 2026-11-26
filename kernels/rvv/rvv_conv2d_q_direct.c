/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: octo-numerics. conv2d_q on RVV: for each (oc, oh) the int64 accumulator row is updated
 * tap by tap, vectorised over the valid output columns of that tap (strided input load, sign-extend
 * to int32, vwmacc.vx into int64 lanes). Integer sums: identical to the reference in any order. */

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
#ifndef MBQ_CONV_OWMAX
#define MBQ_CONV_OWMAX 4096
#endif
static int64_t mbq_conv_acc[MBQ_CONV_OWMAX];
void kernel_conv2d_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC,
                     int KH, int KW, int SH, int SW, int PH, int PW, int relu) {
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    if (OW > MBQ_CONV_OWMAX) { for (;;) {} }
    long *acc = (long *)(void *)mbq_conv_acc;       /* Zephyr int64_t is long long */
    for (int nb = 0; nb < N; nb++)
      for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++) {
          for (int ow = 0; ow < OW; ow++) mbq_conv_acc[ow] = 0;
          for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++) {
              const int ih = oh * SH - PH + kh;
              if (ih < 0 || ih >= IH) continue;
              const long xrow = (((long)nb * IC + ic) * IH + ih) * IW;
              for (int kw = 0; kw < KW; kw++) {
                const int32_t wv = mbq_ld(w, (((long)oc * IC + ic) * KH + kh) * KW + kw, wb);
                if (wv == 0) continue;
                int ow0 = PW - kw > 0 ? (PW - kw + SW - 1) / SW : 0;
                int ow1 = (IW - 1 + PW - kw) / SW;
                if (ow1 > OW - 1) ow1 = OW - 1;
                const long base = xrow - PW + kw;
                for (int o = ow0; o <= ow1; ) {
                  size_t vl = __riscv_vsetvl_e32m2(ow1 - o + 1);
                  vint32m2_t xv;
                  if (xb == 16)
                    xv = __riscv_vsext_vf2_i32m2(__riscv_vlse16_v_i16m1((const int16_t *)x + base + (long)o * SW,
                                                                         (ptrdiff_t)(2 * SW), vl), vl);
                  else
                    xv = __riscv_vsext_vf4_i32m2(__riscv_vlse8_v_i8mf2((const int8_t *)x + base + (long)o * SW,
                                                                        (ptrdiff_t)SW, vl), vl);
                  vint64m4_t av = __riscv_vle64_v_i64m4(acc + o, vl);
                  av = __riscv_vwmacc_vx_i64m4(av, wv, xv, vl);
                  __riscv_vse64_v_i64m4(acc + o, av, vl);
                  o += (int)vl;
                }
              }
            }
          for (int ow = 0; ow < OW; ow++) {
            int64_t a = mbq_conv_acc[ow];
            if (bias) a += bias[oc];
            mbq_st(y, (((long)nb * OC + oc) * OH + oh) * OW + ow, yb, mbq_rq((double)a * mult[oc]), relu);
          }
        }
}
