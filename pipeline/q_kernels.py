"""Reference kernels for the dtype-generic int8/int16 "q" ops (octo-numerics).

Emitted by experiments' q16_rewrite.py; host model mb_q_host.py (bit-exact; see its docstring for
the arithmetic). Every q kernel takes each activation operand as `const void *` plus its width in
bits (8 or 16) and writes int8 or int16 codes. All rescaling is IEEE double, one operation at a
time in a fixed order (build with -ffp-contract=off), so x86, Spike and RTL agree bit for bit:
    mbq_rha(t) = t >= 0 ? floor(t + 0.5) : ceil(t - 0.5)
Integer products accumulate in int64. No transcendental libm call (exp is a baked table).
"""
from __future__ import annotations

_HELPERS = r"""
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
"""


def _impl(body: str) -> str:
    return _HELPERS + body


SIGS = {
    "requant_q": "void kernel_requant_q(const void *x, int xb, void *y, int yb, long n, double m)",
    "linear_q": ("void kernel_linear_q(const void *x, int xb, const void *w, int wb, const int64_t *bias, "
                 "const double *mult, void *y, int yb, int M, int K, int N, int relu)"),
    "conv2d_q": ("void kernel_conv2d_q(const void *x, int xb, const void *w, int wb, const int64_t *bias, "
                 "const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC, "
                 "int KH, int KW, int SH, int SW, int PH, int PW, int relu)"),
    "add_q": ("void kernel_add_q(const void *a, int ab, const void *b, int bb, void *y, int yb, long n, "
              "double ma, double mb, int relu)"),
    "add_c1_q": ("void kernel_add_c1_q(const void *g, int gb, const void *x, int xb, void *y, int yb, "
                 "int N, int C, int HW, double mg, double mx)"),
    "mul_c1_q": ("void kernel_mul_c1_q(const void *g, int gb, const void *x, int xb, void *y, int yb, "
                 "int N, int C, int HW, double m)"),
    "relu_q": "void kernel_relu_q(const void *x, int xb, void *y, int yb, long n, double m)",
    "layer_norm_q": ("void kernel_layer_norm_q(const void *x, int xb, const double *gmul, const double *badd, "
                     "void *y, int yb, int M, int K, double s2, double eps, int relu)"),
    "lut_q": "void kernel_lut_q(const void *x, int xb, const int32_t *table, void *y, int yb, long n)",
    "permute_q": ("void kernel_permute_q(const void *x, int xb, void *y, int yb, int d0, int d1, int d2, int d3, "
                  "int p0, int p1, int p2, int p3, double m)"),
    "slice_q": ("void kernel_slice_q(const void *x, int xb, void *y, int yb, int N, int IC, int c0, int c1, "
                "long HW, double m)"),
    "cat_q": ("void kernel_cat_q(const void *const *ins, const int *bits, const int *cs, const double *ms, "
              "int n_in, void *y, int yb, int N, long HW)"),
    "attn_q": ("void kernel_attn_q(const void *q, int qb, const void *k, int kb, const void *v, int vb, "
               "const int8_t *mask, const double *eh, const double *el, void *y, int yb, "
               "int B, int M, int N, int Dk, int Dv, double c1, double c2, double mv)"),
}

BODIES = {
    "requant_q": r"""
void kernel_requant_q(const void *x, int xb, void *y, int yb, long n, double m) {
    for (long i = 0; i < n; i++) mbq_st(y, i, yb, mbq_rq((double)mbq_ld(x, i, xb) * m), 0);
}
""",
    "linear_q": r"""
void kernel_linear_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int M, int K, int N, int relu) {
    for (int r = 0; r < M; r++) {
        for (int n = 0; n < N; n++) {
            int64_t acc = mbq_dot(x, xb, (long)r * K, w, wb, (long)n * K, K);
            if (bias) acc += bias[n];
            mbq_st(y, (long)r * N + n, yb, mbq_rq((double)acc * mult[n]), relu);
        }
    }
}
""",
    "conv2d_q": r"""
/* Direct convolution; per output row the valid kernel taps are computed once (zero padding
 * contributes nothing), and for each (oc, ic, kh, kw) the tap is accumulated across the row's
 * valid output columns. Integer sums, so the result is independent of loop order. */
#ifndef MBQ_CONV_OWMAX
#define MBQ_CONV_OWMAX 4096
#endif
static int64_t mbq_conv_acc[MBQ_CONV_OWMAX];
void kernel_conv2d_q(const void *x, int xb, const void *w, int wb, const int64_t *bias,
                     const double *mult, void *y, int yb, int N, int IC, int IH, int IW, int OC,
                     int KH, int KW, int SH, int SW, int PH, int PW, int relu) {
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    if (OW > MBQ_CONV_OWMAX) { for (;;) {} }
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
                const int64_t wv = mbq_ld(w, (((long)oc * IC + ic) * KH + kh) * KW + kw, wb);
                if (wv == 0) continue;
                /* valid ow: 0 <= ow*SW - PW + kw < IW */
                int ow0 = PW - kw > 0 ? (PW - kw + SW - 1) / SW : 0;
                int ow1 = (IW - 1 + PW - kw) / SW;          /* inclusive */
                if (ow1 > OW - 1) ow1 = OW - 1;
                const long base = xrow - PW + kw;
                if (xb == 16) {
                    const int16_t *xp = (const int16_t *)x + base;
                    for (int ow = ow0; ow <= ow1; ow++) mbq_conv_acc[ow] += wv * xp[(long)ow * SW];
                } else {
                    const int8_t *xp = (const int8_t *)x + base;
                    for (int ow = ow0; ow <= ow1; ow++) mbq_conv_acc[ow] += wv * xp[(long)ow * SW];
                }
              }
            }
          for (int ow = 0; ow < OW; ow++) {
            int64_t acc = mbq_conv_acc[ow];
            if (bias) acc += bias[oc];
            mbq_st(y, (((long)nb * OC + oc) * OH + oh) * OW + ow, yb, mbq_rq((double)acc * mult[oc]), relu);
          }
        }
}
""",
    "add_q": r"""
void kernel_add_q(const void *a, int ab, const void *b, int bb, void *y, int yb, long n,
                  double ma, double mb, int relu) {
    for (long i = 0; i < n; i++) {
        const double ta = (double)mbq_ld(a, i, ab) * ma;
        const double tb = (double)mbq_ld(b, i, bb) * mb;
        mbq_st(y, i, yb, mbq_rq(ta + tb), relu);
    }
}
""",
    "add_c1_q": r"""
void kernel_add_c1_q(const void *g, int gb, const void *x, int xb, void *y, int yb,
                     int N, int C, int HW, double mg, double mx) {
    for (int nb = 0; nb < N; nb++)
      for (int c = 0; c < C; c++) {
        const double tg = (double)mbq_ld(g, c, gb) * mg;
        for (int j = 0; j < HW; j++) {
            const long i = ((long)nb * C + c) * HW + j;
            const double tx = (double)mbq_ld(x, i, xb) * mx;
            mbq_st(y, i, yb, mbq_rq(tg + tx), 0);
        }
      }
}
""",
    "mul_c1_q": r"""
void kernel_mul_c1_q(const void *g, int gb, const void *x, int xb, void *y, int yb,
                     int N, int C, int HW, double m) {
    for (int nb = 0; nb < N; nb++)
      for (int c = 0; c < C; c++) {
        const int64_t gv = mbq_ld(g, c, gb);
        for (int j = 0; j < HW; j++) {
            const long i = ((long)nb * C + c) * HW + j;
            mbq_st(y, i, yb, mbq_rq((double)(gv * (int64_t)mbq_ld(x, i, xb)) * m), 0);
        }
      }
}
""",
    "relu_q": r"""
void kernel_relu_q(const void *x, int xb, void *y, int yb, long n, double m) {
    for (long i = 0; i < n; i++) {
        int64_t v = mbq_ld(x, i, xb);
        if (v < 0) v = 0;
        mbq_st(y, i, yb, mbq_rq((double)v * m), 0);
    }
}
""",
    "layer_norm_q": r"""
void kernel_layer_norm_q(const void *x, int xb, const double *gmul, const double *badd,
                         void *y, int yb, int M, int K, double s2, double eps, int relu) {
    for (int r = 0; r < M; r++) {
        const long o = (long)r * K;
        int64_t S = 0, Q = 0;
        for (int k = 0; k < K; k++) { const int64_t v = mbq_ld(x, o + k, xb); S += v; Q += v * v; }
        const double mu = (double)S / (double)K;
        const double var = (double)Q / (double)K - mu * mu;
        const double inv = 1.0 / sqrt(var * s2 + eps);
        for (int k = 0; k < K; k++) {
            const double t1 = (double)mbq_ld(x, o + k, xb) - mu;
            const double t2 = t1 * inv;
            const double t3 = t2 * gmul[k];
            mbq_st(y, o + k, yb, mbq_rq(t3 + badd[k]), relu);
        }
    }
}
""",
    "lut_q": r"""
void kernel_lut_q(const void *x, int xb, const int32_t *table, void *y, int yb, long n) {
    for (long i = 0; i < n; i++) {
        const int32_t v = mbq_ld(x, i, xb);
        int64_t r;
        if (xb == 8) {
            r = table[v + 128];
        } else {
            const int32_t u = v + 32768, h = u >> 8, l = u & 255;
            const int64_t a = table[h], d = (int64_t)table[h + 1] - a;
            r = a + ((d * l + 128) >> 8);
        }
        mbq_st(y, i, yb, r, 0);
    }
}
""",
    "permute_q": r"""
void kernel_permute_q(const void *x, int xb, void *y, int yb, int d0, int d1, int d2, int d3,
                      int p0, int p1, int p2, int p3, double m) {
    const long din[4] = { d0, d1, d2, d3 };
    const long sin[4] = { (long)d1 * d2 * d3, (long)d2 * d3, d3, 1 };
    const int perm[4] = { p0, p1, p2, p3 };
    long od[4], os[4];
    for (int k = 0; k < 4; k++) { od[k] = din[perm[k]]; os[k] = sin[perm[k]]; }
    long w = 0;
    for (long o0 = 0; o0 < od[0]; o0++)
      for (long o1 = 0; o1 < od[1]; o1++)
        for (long o2 = 0; o2 < od[2]; o2++) {
          const long base = o0 * os[0] + o1 * os[1] + o2 * os[2];
          for (long o3 = 0; o3 < od[3]; o3++)
            mbq_st(y, w++, yb, mbq_rq((double)mbq_ld(x, base + o3 * os[3], xb) * m), 0);
        }
}
""",
    "slice_q": r"""
void kernel_slice_q(const void *x, int xb, void *y, int yb, int N, int IC, int c0, int c1,
                    long HW, double m) {
    long w = 0;
    for (int nb = 0; nb < N; nb++)
      for (int c = c0; c < c1; c++)
        for (long j = 0; j < HW; j++)
          mbq_st(y, w++, yb, mbq_rq((double)mbq_ld(x, ((long)nb * IC + c) * HW + j, xb) * m), 0);
}
""",
    "cat_q": r"""
void kernel_cat_q(const void *const *ins, const int *bits, const int *cs, const double *ms,
                  int n_in, void *y, int yb, int N, long HW) {
    long w = 0;
    for (int nb = 0; nb < N; nb++)
      for (int t = 0; t < n_in; t++) {
        const long len = (long)cs[t] * HW, off = (long)nb * len;
        for (long j = 0; j < len; j++)
          mbq_st(y, w++, yb, mbq_rq((double)mbq_ld(ins[t], off + j, bits[t]) * ms[t]), 0);
      }
}
""",
    "attn_q": r"""
#ifndef MBQ_ATTN_NMAX
#define MBQ_ATTN_NMAX 4096
#endif
static int64_t mbq_attn_z[MBQ_ATTN_NMAX];
static int64_t mbq_attn_p[MBQ_ATTN_NMAX];
static int64_t mbq_attn_o[MBQ_ATTN_NMAX];
void kernel_attn_q(const void *q, int qb, const void *k, int kb, const void *v, int vb,
                   const int8_t *mask, const double *eh, const double *el, void *y, int yb,
                   int B, int M, int N, int Dk, int Dv, double c1, double c2, double mv) {
    if (N > MBQ_ATTN_NMAX || Dv > MBQ_ATTN_NMAX) { for (;;) {} }   /* configuration error: never silently wrong */
    for (int b = 0; b < B; b++)
      for (int i = 0; i < M; i++) {
        const long qo = ((long)b * M + i) * Dk;
        int64_t zmax = INT64_MIN;
        for (int j = 0; j < N; j++) {
            const long ko = ((long)b * N + j) * Dk;
            const int64_t a = mbq_dot(q, qb, qo, k, kb, ko, Dk);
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
        for (int d = 0; d < Dv; d++) mbq_attn_o[d] = 0;
        for (int j = 0; j < N; j++) {
            const int64_t pj = mbq_attn_p[j];
            if (pj == 0) continue;
            const long vo = ((long)b * N + j) * Dv;
            if (vb == 8) { const int8_t *vp = (const int8_t *)v + vo; for (int d = 0; d < Dv; d++) mbq_attn_o[d] += pj * vp[d]; }
            else { const int16_t *vp = (const int16_t *)v + vo; for (int d = 0; d < Dv; d++) mbq_attn_o[d] += pj * vp[d]; }
        }
        for (int d = 0; d < Dv; d++) {
            const double t = (double)mbq_attn_o[d] * mv;
            mbq_st(y, ((long)b * M + i) * Dv + d, yb, mbq_rq(t / (double)P), 0);
        }
      }
}
""",
}


def register(KernelSpec, KERNEL_SPECS, argtypes):
    for op, sig in SIGS.items():
        KERNEL_SPECS[op] = KernelSpec(
            op=op, signature=sig,
            semantics=("dtype-generic int8/int16 q op; arithmetic specified in "
                       "experiments' mb_q_host.py (bit-exact host model). " + __doc__.split("\n")[2]),
            reference_impl=_impl(BODIES[op]),
            argtypes_factory=argtypes,   # placeholder: verified end to end against the host model
        )
