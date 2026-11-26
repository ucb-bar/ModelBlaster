/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: octo-numerics. conv2d_q on RVV: for each (oc, oh) the int64 accumulator row is updated
 * tap by tap, vectorised over the valid output columns of that tap (vwmacc.vx into int64 lanes).
 * Unit-stride loads only: for stride 2 the input is de-interleaved once per call into a static
 * int32 workspace [N][IC][IH][parity][ceil(IW/2)]; stride 1 reads it in place (as int32 copy).
 * No reductions. Integer sums: identical to the reference in any order. */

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
#define MBQ_CONV_WS (3u << 20)
static int32_t mbq_conv_xd[MBQ_CONV_WS];
void kernel_conv2d_q_ref(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                         const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW, int relu);
void kernel_conv2d_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC,
                     int KH, int KW, int SH, int SW, int PH, int PW, int relu) {
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    const int HW2 = (IW + 1) / 2, RW = (SW == 2) ? 2 * HW2 : IW;      /* workspace row length */
    if (OW > MBQ_CONV_OWMAX || (SW != 1 && SW != 2) || (size_t)N * IC * IH * RW > MBQ_CONV_WS) {
        kernel_conv2d_q_ref(x, xb, w, wb, bias, mult, y, yb, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW, relu);
        return;
    }
    for (long r = 0; r < (long)N * IC * IH; r++)
        for (int c = 0; c < IW; c++) {
            const int32_t v = mbq_ld(x, r * IW + c, xb);
            if (SW == 2) mbq_conv_xd[r * RW + (c & 1) * HW2 + (c >> 1)] = v;
            else mbq_conv_xd[r * RW + c] = v;
        }
    long *acc = (long *)(void *)mbq_conv_acc;       /* Zephyr int64_t is long long */
    for (int nb = 0; nb < N; nb++)
      for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++) {
          for (int ow = 0; ow < OW; ow++) mbq_conv_acc[ow] = 0;
          for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++) {
              const int ih = oh * SH - PH + kh;
              if (ih < 0 || ih >= IH) continue;
              const int32_t *xrow = mbq_conv_xd + (((long)nb * IC + ic) * IH + ih) * RW;
              for (int kw = 0; kw < KW; kw++) {
                const int32_t wv = mbq_ld(w, (((long)oc * IC + ic) * KH + kh) * KW + kw, wb);
                if (wv == 0) continue;
                int ow0 = PW - kw > 0 ? (PW - kw + SW - 1) / SW : 0;
                int ow1 = (IW - 1 + PW - kw) / SW;
                if (ow1 > OW - 1) ow1 = OW - 1;
                /* input column of output ow: c = ow*SW - PW + kw */
                const int32_t *src;
                if (SW == 2) {
                    const int c0 = -PW + kw;                       /* column at ow = 0 */
                    const int par = c0 & 1;                        /* c0 may be negative */
                    const int half = (c0 - par) / 2;               /* c = 2*(ow + half) + par */
                    src = xrow + par * HW2 + half;                 /* src[ow] = x[c] */
                } else {
                    src = xrow - PW + kw;
                }
                for (int o = ow0; o <= ow1; ) {
                  size_t vl = __riscv_vsetvl_e32m2(ow1 - o + 1);
                  vint32m2_t xv = __riscv_vle32_v_i32m2(src + o, vl);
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

/* scalar fallback: the reference algorithm */
void kernel_conv2d_q_ref(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                         const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW, int relu) {
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    for (int nb = 0; nb < N; nb++)
      for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++)
          for (int ow = 0; ow < OW; ow++) {
            int64_t a = 0;
            for (int ic = 0; ic < IC; ic++)
              for (int kh = 0; kh < KH; kh++) {
                const int ih = oh * SH - PH + kh;
                if (ih < 0 || ih >= IH) continue;
                for (int kw = 0; kw < KW; kw++) {
                  const int iw = ow * SW - PW + kw;
                  if (iw < 0 || iw >= IW) continue;
                  a += (int64_t)mbq_ld(x, (((long)nb * IC + ic) * IH + ih) * IW + iw, xb) *
                       (int64_t)mbq_ld(w, (((long)oc * IC + ic) * KH + kh) * KW + kw, wb);
                }
              }
            if (bias) a += bias[oc];
            mbq_st(y, (((long)nb * OC + oc) * OH + oh) * OW + ow, yb, mbq_rq((double)a * mult[oc]), relu);
          }
}
