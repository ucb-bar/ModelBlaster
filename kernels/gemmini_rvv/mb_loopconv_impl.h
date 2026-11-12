/* mb_loopconv_impl.h -- racing-opt shared implementation of the gemmini_rvv
 * loop_conv_ws raw-accumulator convolution, included by
 * gemmini_rvv_conv2d_s8_pc_gemmini_loopconv_rawacc.c and
 * gemmini_rvv_conv2d_s8_pc_x_gemmini_loopconv_rawacc.c (kernels.c concatenates
 * both when a graph has both op kinds; the guard keeps one copy). See the
 * conv2d_s8_pc file for the design notes. */
#ifndef MB_LOOPCONV_IMPL_H
#define MB_LOOPCONV_IMPL_H
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
/* v0.11 intrinsics (no explicit vxrm): RNU is the vxrm reset value and is set
 * explicitly at kernel entry; drop the argument. */
#define MB_RQ_OLD_INTRIN 1
#define __riscv_vsmul_vv_i32m8(a, b, rm, vl) __riscv_vsmul_vv_i32m8(a, b, vl)
#define __riscv_vssra_vv_i32m8(a, b, rm, vl) __riscv_vssra_vv_i32m8(a, b, vl)
#define __riscv_vsmul_vv_i32m4(a, b, rm, vl) __riscv_vsmul_vv_i32m4(a, b, vl)
#define __riscv_vssra_vv_i32m4(a, b, rm, vl) __riscv_vssra_vv_i32m4(a, b, vl)
#define __riscv_vsmul_vx_i32m8(a, b, rm, vl) __riscv_vsmul_vx_i32m8(a, b, vl)
#define __riscv_vssra_vx_i32m8(a, b, rm, vl) __riscv_vssra_vx_i32m8(a, b, vl)
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif
#include <gemmini.h>
#include <gemmini_params.h>

#ifndef MB_LC_DRAIN_ELEMS
#define MB_LC_DRAIN_ELEMS ((ACC_ROWS / 2) * DIM)   /* one acc half, int32 */
#endif

static uint32_t mb_lc_c_row = 0;                    /* mirrors ex_c_addr_start */
static elem_t mb_lc_sink[8192] __attribute__((aligned(64)));
static acc_t mb_lc_drain[2][MB_LC_DRAIN_ELEMS] __attribute__((aligned(64)));

typedef struct {
    int porow, pocol, poch;          /* tile origin (output coords / channel) */
    int porows_, pocols_, pochs_;    /* tile extent */
} mb_lc_tile_t;

static inline int32_t mb_lc_requant_scalar(int32_t acc, int32_t m, int32_t sh,
                                           int32_t off, int32_t lo, int32_t hi)
{
    int64_t prod = (int64_t)acc * (int64_t)m;
    prod = (prod + ((int64_t)1 << 30)) >> 31;
    int32_t s = (int32_t)prod;
    if (sh > 0) s = (int32_t)(((int64_t)s + ((int64_t)1 << (sh - 1))) >> sh);
    else if (sh < 0) s <<= (-sh);
    s += off;
    if (s < lo) s = lo;
    if (s > hi) s = hi;
    return s;
}

/* Scalar NHWC reference path (unsupported shapes only). */
typedef struct {           /* conv2d_s8_pc_x epilogue / addressing */
    int in_ps, out_ps, up, rq2, m2, sh2, lo2, hi2;
} mb_lc_x_t;

static inline int32_t mb_lc_rq2_scalar(int32_t v, const mb_lc_x_t *x)
{
    if (!x->rq2) return v;
    return mb_lc_requant_scalar(v, x->m2, x->sh2, 0, x->lo2, x->hi2);
}

static void mb_lc_conv_scalar_nhwc(const int8_t *input, const int8_t *weight,
        const int32_t *bias, int8_t *output, int N, int IC, int IH, int IW,
        int OC, int KH, int KW, int SH, int SW, int PH, int PW,
        int input_offset, int filter_offset, int output_offset,
        const int32_t *mult, const int32_t *shift, int lo, int hi, const mb_lc_x_t *x)
{
    const int OH = (IH + 2*PH - KH) / SH + 1;
    const int OW = (IW + 2*PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++)
          for (int oc = 0; oc < OC; oc++) {
            int32_t acc = bias ? bias[oc] : 0;
            for (int kh = 0; kh < KH; kh++) {
              const int ih = oh*SH - PH + kh;
              for (int kw = 0; kw < KW; kw++) {
                const int iw = ow*SW - PW + kw;
                for (int ic = 0; ic < IC; ic++) {
                  int32_t v = input_offset;
                  if (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
                    v += input[(((size_t)n*IH + ih)*IW + iw)*x->in_ps + ic];
                  acc += v * ((int32_t)weight[((size_t)(kh*KW + kw)*IC + ic)*OC + oc]
                              + filter_offset);
                }
              }
            }
            const int8_t r = (int8_t)mb_lc_rq2_scalar(mb_lc_requant_scalar(acc, mult[oc],
                                             shift[oc], output_offset, lo, hi), x);
            for (int dy = 0; dy < x->up; dy++)
              for (int dx = 0; dx < x->up; dx++)
                output[(((size_t)n*OH*x->up + oh*x->up + dy)*OW*x->up + ow*x->up + dx)*x->out_ps + oc] = r;
          }
}

/* Requantize n int32 lanes with per-lane multiplier/shift vectors (RNU). */
static inline void mb_lc_rq_vec(const int32_t *src, int8_t *dst,
        const int32_t *m, const int32_t *sh, int off, int lo, int hi, size_t n,
        const mb_lc_x_t *x)
{
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t a  = __riscv_vle32_v_i32m8(src, vl);
        vint32m8_t vm = __riscv_vle32_v_i32m8(m, vl);
        vuint32m8_t vs = __riscv_vle32_v_u32m8((const uint32_t *)sh, vl);
        a = __riscv_vsmul_vv_i32m8(a, vm, __RISCV_VXRM_RNU, vl);
        a = __riscv_vssra_vv_i32m8(a, vs, __RISCV_VXRM_RNU, vl);
        a = __riscv_vadd_vx_i32m8(a, off, vl);
        a = __riscv_vmax_vx_i32m8(a, lo, vl);
        a = __riscv_vmin_vx_i32m8(a, hi, vl);
        if (x->rq2) {   /* exact integer replacement of cat's per-input requant */
            a = __riscv_vsmul_vx_i32m8(a, x->m2, __RISCV_VXRM_RNU, vl);
            if (x->sh2) a = __riscv_vssra_vx_i32m8(a, (size_t)x->sh2, __RISCV_VXRM_RNU, vl);
            a = __riscv_vmax_vx_i32m8(a, x->lo2, vl);
            a = __riscv_vmin_vx_i32m8(a, x->hi2, vl);
        }
        vint16m4_t h = __riscv_vncvt_x_x_w_i16m4(a, vl);
        vint8m2_t  b = __riscv_vncvt_x_x_w_i8m2(h, vl);
        __riscv_vse8_v_i8m2(dst, b, vl);
        src += vl; dst += vl; m += vl; sh += vl; n -= vl;
    }
}

/* Replicated per-channel tables: rep[i] = tab[c0 + i % P], i < L. */
enum { MB_LC_REP = 256 };

/* Requantize one drained tile into NHWC output (pixel stride x->out_ps,
 * nearest upsample x->up written in the store addressing). */
static void mb_lc_requant_tile(const acc_t *drain, const mb_lc_tile_t *t,
        int8_t *output, int OW, int OC,
        const int32_t *mult, const int32_t *shift,
        int32_t *rep_m, int32_t *rep_s, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x)
{
    const int P = t->pochs_;
    const int up = x->up, ops = x->out_ps;
    const size_t OWu = (size_t)OW * up;
    if (up == 1 && P == OC && ops == OC && P <= MB_LC_REP / 2) {
        /* Flat runs: a row of k pixels is k*P contiguous int32 in the drain
         * (stride P) and k*P contiguous output bytes. */
        const int ppv = MB_LC_REP / P;
        const int L = ppv * P;
        if (*rep_key != t->poch * 4096 + P) {
            for (int i = 0; i < L; i++) {
                rep_m[i] = mult[t->poch + i % P];
                rep_s[i] = shift[t->poch + i % P];
            }
            *rep_key = t->poch * 4096 + P;
        }
        for (int r = 0; r < t->porows_; r++) {
            const acc_t *src = drain + (size_t)r * t->pocols_ * P;
            int8_t *dst = output + ((size_t)(t->porow + r) * OW + t->pocol) * OC + t->poch;
            size_t n = (size_t)t->pocols_ * P;
            while (n > 0) {
                size_t c = n < (size_t)L ? n : (size_t)L;
                mb_lc_rq_vec(src, dst, rep_m, rep_s, off, lo, hi, c, x);
                src += c; dst += c; n -= c;
            }
        }
        return;
    }
    /* Per pixel: requantize its P channels once into a small buffer, then
     * store the bytes up*up times. */
    int8_t pix[1024];
    for (int r = 0; r < t->porows_; r++)
        for (int p = 0; p < t->pocols_; p++) {
            const acc_t *src = drain + ((size_t)r * t->pocols_ + p) * P;
            const size_t oh = (size_t)(t->porow + r), ow = (size_t)(t->pocol + p);
            int8_t *d0 = output + ((oh * up) * OWu + ow * up) * ops + t->poch;
            if (up == 1 && P <= 1024) {
                mb_lc_rq_vec(src, d0, mult + t->poch, shift + t->poch, off, lo, hi, (size_t)P, x);
                continue;
            }
            for (int c0 = 0; c0 < P; c0 += 1024) {
                const int cn = P - c0 < 1024 ? P - c0 : 1024;
                mb_lc_rq_vec(src + c0, pix, mult + t->poch + c0, shift + t->poch + c0,
                             off, lo, hi, (size_t)cn, x);
                for (int dy = 0; dy < up; dy++)
                    for (int dx = 0; dx < up; dx++) {
                        int8_t *d = d0 + ((size_t)dy * OWu + dx) * ops + c0;
                        for (size_t i = 0; i < (size_t)cn; ) {
                            size_t vl = __riscv_vsetvl_e8m8((size_t)cn - i);
                            __riscv_vse8_v_i8m8(d + i, __riscv_vle8_v_i8m8(pix + i, vl), vl);
                            i += vl;
                        }
                    }
            }
        }
}

static void mb_lc_conv(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max, const mb_lc_x_t *x)
{
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");   /* RNU */
    const int OH = (IH + 2*PH - KH) / SH + 1;
    const int OW = (IW + 2*PW - KW) / SW + 1;
    int ok = (KH == KW) && (SH == SW) && (PH == PW) && PH < KH
             && input_offset == 0 && filter_offset == 0 && N == 1
             && OC <= 65535 && IC <= 65535 && x->in_ps <= 65535
             && (x->up == 1 || x->up == 2) && x->sh2 >= 0 && x->sh2 <= 31;
    for (int oc = 0; ok && oc < OC; oc++)
        if (output_shift[oc] < 0 || output_shift[oc] > 31) ok = 0;
    if (!ok) {
        mb_lc_conv_scalar_nhwc(input, weight, bias, output, N, IC, IH, IW, OC,
            KH, KW, SH, SW, PH, PW, input_offset, filter_offset, output_offset,
            output_multiplier, output_shift, activation_min, activation_max, x);
        return;
    }

    const int kernel_dim = KH, stride = SH, padding = PH;
    const int in_stride = x->in_ps, weight_stride = OC;

    /* ---- tile sizes: gemmini.h tiled_conv_stride_auto's heuristic, no pool,
     * minus the 'downsample' special case (we never pass a 1x1/s2 loop as
     * downsample; it is an ordinary strided loop here). ---- */
    int args[] = {1, OH, OW, OC, kernel_dim, kernel_dim, IC};
    const int max_args[] = {1, OH, OW, OC, kernel_dim, kernel_dim, IC};
    const int max_spad_rows = BANK_NUM * BANK_ROWS / 2;
    const int max_acc_rows = ACC_ROWS / 2;
#define MB_LC_ROWS(ACC, A) tiled_conv_total_spad_rows((ACC), stride, 1, 1, false, false, false, \
        (A)[0], (A)[1], (A)[2], (A)[3], (A)[4], (A)[5], (A)[6], 1, 1)
    int spad_rows = MB_LC_ROWS(false, args), acc_rows = MB_LC_ROWS(true, args);
    while (spad_rows > max_spad_rows || acc_rows > max_acc_rows) {
        int max_val = -1, max_idx = -1;
        for (int i = 0; i < 7; i++)
            if (!(i == 2 && args[i] <= DIM && args[1] > 1) && args[i] > max_val) {
                max_val = args[i]; max_idx = i;
            }
        if (max_idx == 3 || max_idx == 6) {
            if (args[max_idx] % DIM != 0) args[max_idx] = (args[max_idx] / DIM) * DIM;
            else args[max_idx] -= DIM;
            if (args[max_idx] == 0) args[max_idx] = 1;
        } else {
            args[max_idx]--;
        }
        spad_rows = MB_LC_ROWS(false, args); acc_rows = MB_LC_ROWS(true, args);
    }
    for (int grew = 1; grew; ) {
        grew = 0;
        int c[7]; for (int i = 0; i < 7; i++) c[i] = args[i];
        c[2]++;
        if (c[2] <= max_args[2] && MB_LC_ROWS(false, c) <= max_spad_rows
                && MB_LC_ROWS(true, c) <= max_acc_rows) { args[2] = c[2]; grew = 1; }
    }
    for (int grew = 1; grew; ) {
        grew = 0;
        for (int i = 0; i < 7; i++) {
            int c[7]; for (int j = 0; j < 7; j++) c[j] = args[j];
            c[i]++;
            if (c[i] <= max_args[i] && MB_LC_ROWS(false, c) <= max_spad_rows
                    && MB_LC_ROWS(true, c) <= max_acc_rows) { args[i] = c[i]; grew = 1; }
        }
    }
#undef MB_LC_ROWS
    const int porows = args[1], pocols = args[2], pochs = args[3];
    const int krows = args[4], kcols = args[5], kchs = args[6];

    const size_t num_kch = (size_t)ceil_divide_int(IC, kchs);
    const size_t num_poch = (size_t)ceil_divide_int(OC, pochs);
    const size_t num_porow = (size_t)ceil_divide_int(OH, porows);
    const size_t num_pocol = (size_t)ceil_divide_int(OW, pocols);
    const size_t num_krow = (size_t)ceil_divide_int(kernel_dim, krows);
    const size_t num_kcol = (size_t)ceil_divide_int(kernel_dim, kcols);
    const bool b_reuse = num_kch * num_poch * num_krow * num_kcol <= 2;
    const bool a_reuse = num_kch * num_krow * num_kcol * num_porow * num_pocol <= 2;

    bool no_bias = false;
    const acc_t *bias_base = bias;
    if (bias_base == NULL) { bias_base = (const acc_t *)1; no_bias = true; }

#ifndef MB_UNIT_USERMODE   /* unit tests under pk run in U-mode */
    asm volatile("csrs mstatus, %0" : : "r"(0x18000) : "memory");
#endif
    gemmini_flush(0);
    gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, 0, 1, stride, false, false, false);

    static int32_t rep_m[MB_LC_REP], rep_s[MB_LC_REP];
    int rep_key = -1;

    const int ngroups = (int)(num_porow * num_pocol * num_poch);
    mb_lc_tile_t tiles[2];

#define MB_LC_TILE_OF(G, T) do {                                               \
        int _g = (G);                                                           \
        const int _poch_i = _g % (int)num_poch; _g /= (int)num_poch;            \
        const int _pocol_i = _g % (int)num_pocol; _g /= (int)num_pocol;         \
        (T).porow = _g * porows; (T).pocol = _pocol_i * pocols;                 \
        (T).poch = _poch_i * pochs;                                             \
        (T).porows_ = OH - (T).porow > porows ? porows : OH - (T).porow;        \
        (T).pocols_ = OW - (T).pocol > pocols ? pocols : OW - (T).pocol;        \
        (T).pochs_ = OC - (T).poch > pochs ? pochs : OC - (T).poch;             \
    } while (0)

    /* Issue every k-tile loop of one output tile group, then the raw drain. */
#define MB_LC_ISSUE(T, DRAIN) do {                                              \
        const int porow_ = (T).porow, pocol_ = (T).pocol, poch_ = (T).poch;     \
        const int orow = porow_, ocol = pocol_;                                 \
        gemmini_extended_config_st(0, NO_ACTIVATION, ACC_SCALE_IDENTITY);      \
        for (int krow = 0; krow < kernel_dim; krow += krows) {                  \
          const int irow = orow * stride + krow - padding;                      \
          for (int kcol = 0; kcol < kernel_dim; kcol += kcols) {                \
            const int icol = ocol * stride + kcol - padding;                    \
            for (int kch = 0; kch < IC; kch += kchs) {                          \
              size_t a_spad_id = 0, b_spad_id = 0;                              \
              if (a_reuse) a_spad_id = (kch + krow + kcol + porow_ + pocol_) == 0 ? 1 : 2; \
              if (b_reuse) b_spad_id = (kch + poch_ + krow + kcol) == 0 ? 1 : 2; \
              const int last = !(krow + krows < kernel_dim || kcol + kcols < kernel_dim \
                                 || kch + kchs < IC);                           \
              elem_t *out = last ? mb_lc_sink : NULL;                           \
              const acc_t *bias_ = (krow > 0 || kcol > 0 || kch > 0) ? NULL : bias_base + poch_; \
              const int porows_ = (T).porows_, pocols_ = (T).pocols_, pochs_ = (T).pochs_; \
              const int krows_ = kernel_dim - krow > krows ? krows : kernel_dim - krow; \
              const int kcols_ = kernel_dim - kcol > kcols ? kcols : kernel_dim - kcol; \
              const int kchs_ = IC - kch > kchs ? kchs : IC - kch;              \
              const int ocols_ = pocols_, orows_ = porows_;                     \
              const int icols_ = ocols_ * stride + kcols_ - 1;                  \
              const int irows_ = orows_ * stride + krows_ - 1;                  \
              const int lpad = icol < 0 ? -icol : 0;                            \
              const int rpad = icol + icols_ > IW ? icol + icols_ - IW : 0;     \
              const int upad = irow < 0 ? -irow : 0;                            \
              const int dpad = irow + irows_ > IH ? irow + irows_ - IH : 0;     \
              const elem_t *w_ = weight + ((size_t)krow*kernel_dim*IC + (size_t)kcol*IC + kch) * weight_stride + poch_; \
              const elem_t *in_ = input + ((size_t)(irow + upad) * IW + (icol + lpad)) * in_stride + kch; \
              if (b_reuse && (pocol_ + porow_ > 0)) w_ = NULL;                  \
              if (a_reuse && (poch_ > 0)) in_ = NULL;                           \
              sp_tiled_conv(1, IH, IW, IC, OC, OH, OW, OH, OW,                  \
                  stride, padding, kernel_dim, 1,                               \
                  in_stride, weight_stride, 0,                                  \
                  1, 1, 0,                                                      \
                  1, porows_, pocols_, pochs_, krows_, kcols_, kchs_,           \
                  lpad, rpad, upad, dpad, 0, 0, 0, 0,                           \
                  in_, w_, out, bias_, NO_ACTIVATION, ACC_SCALE_IDENTITY,       \
                  false, false, false, false, false,                            \
                  no_bias, true, false, false, false, a_spad_id, b_spad_id);    \
              if (last) {                                                       \
                const uint32_t half = mb_lc_c_row;                              \
                mb_lc_c_row = (mb_lc_c_row + ACC_ROWS / 2) % ACC_ROWS;          \
                gemmini_extended_config_st((size_t)pochs_ * sizeof(acc_t),      \
                                           NO_ACTIVATION, ACC_SCALE_IDENTITY);  \
                const int area = porows_ * pocols_;                             \
                for (int och = 0; och < pochs_; och += DIM) {                   \
                  const int J = pochs_ - och > DIM ? DIM : pochs_ - och;        \
                  for (int orr = 0; orr < porows_; orr++)                       \
                    for (int occ = 0; occ < pocols_; occ += DIM) {              \
                      const int I = pocols_ - occ > DIM ? DIM : pocols_ - occ;  \
                      const uint32_t row = half + (uint32_t)((och / DIM) * area \
                                         + orr * pocols_ + occ);                \
                      const uint32_t la = (1u << 31) | (1u << 29) | row;        \
                      gemmini_extended_mvout((DRAIN) + ((size_t)orr * pocols_ + occ) * pochs_ + och, \
                                             la, J, I);                         \
                    }                                                           \
                }                                                               \
              }                                                                 \
            }                                                                   \
          }                                                                     \
        }                                                                       \
    } while (0)

    MB_LC_TILE_OF(0, tiles[0]);
    MB_LC_ISSUE(tiles[0], mb_lc_drain[0]);
    for (int g = 0; g < ngroups; g++) {
        gemmini_fence();
        if (g + 1 < ngroups) {
            MB_LC_TILE_OF(g + 1, tiles[(g + 1) & 1]);
            MB_LC_ISSUE(tiles[(g + 1) & 1], mb_lc_drain[(g + 1) & 1]);
        }
        mb_lc_requant_tile(mb_lc_drain[g & 1], &tiles[g & 1], output, OW, OC,
            output_multiplier, output_shift, rep_m, rep_s, &rep_key,
            output_offset, activation_min, activation_max, x);
    }
    gemmini_fence();
#undef MB_LC_TILE_OF
#undef MB_LC_ISSUE
}

#endif /* MB_LOOPCONV_IMPL_H */
