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
#include <string.h>
/* racing-opt isolated targets: the same file builds the Gemmini-only `gemmini`
 * target (no V extension: -march=rv64imafdc). Every RVV helper below has a scalar
 * twin under !MB_HAVE_V; the native-scaling conv paths need none of them on the
 * hot path (Gemmini stores int8 itself, upsample = strided mvouts in path C2). */
#if defined(__riscv_vector)
#define MB_HAVE_V 1
#include <riscv_vector.h>
#else
#define MB_HAVE_V 0
#endif
#if MB_HAVE_V && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
/* v0.11 intrinsics (no explicit vxrm): RNU is the vxrm reset value and is set
 * explicitly at kernel entry; drop the argument. */
#define MB_RQ_OLD_INTRIN 1
#define __riscv_vsmul_vv_i32m8(a, b, rm, vl) __riscv_vsmul_vv_i32m8(a, b, vl)
#define __riscv_vssra_vv_i32m8(a, b, rm, vl) __riscv_vssra_vv_i32m8(a, b, vl)
#define __riscv_vsmul_vv_i32m4(a, b, rm, vl) __riscv_vsmul_vv_i32m4(a, b, vl)
#define __riscv_vssra_vv_i32m4(a, b, rm, vl) __riscv_vssra_vv_i32m4(a, b, vl)
#define __riscv_vsmul_vx_i32m8(a, b, rm, vl) __riscv_vsmul_vx_i32m8(a, b, vl)
#define __riscv_vnclip_wv_i16m4(a, b, rm, vl) __riscv_vnclip_wv_i16m4(a, b, vl)
#define __riscv_vnclip_wx_i8m2(a, b, rm, vl) __riscv_vnclip_wx_i8m2(a, b, vl)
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

#ifdef MB_LC_PROF
#ifndef MB_UNIT_USERMODE
#include <zephyr/sys/printk.h>
#endif
static inline unsigned long mb_lc_rdcycle(void)
{ unsigned long c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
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
    /* s2d != 0: the conv's input is the 2x2 space-to-depth of the stored tensor
     * (s2d_ih x s2d_iw x IC/4, pixel stride in_ps, zero padding s2d_p top/left):
     * element (i, j, (dy*2+dx)*IC/4 + c) = X[2i+dy-p][2j+dx-p][c]. A stride-2
     * KxK conv rewritten (pipeline/fuse_upcat.py s2d_stride2) as a stride-1
     * ceil(K/2) conv; the kernel builds the s2d view while staging the input. */
    int s2d, s2d_ih, s2d_iw, s2d_p;
    /* racing-opt round 2: buffer geometry and Gemmini native output scaling.
     * in_pitch / out_pitch: pixels per row of the input / output BUFFER (>= the
     * logical width; the pointers passed in point at logical pixel (0,0) of the
     * slice). in_halo: the input buffer has a zero ring of width >= PH around the
     * logical image, so path B reads it in place (no pad copy). native: the
     * accumulator is scaled to int8 by Gemmini itself (one fp32 factor gscale,
     * round half to even, ReLU if grelu) and stored by the DMA; no RVV requant. */
    int in_pitch, in_halo, out_pitch, native, grelu;
    float gscale;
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
                  if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                    if (!x->s2d) v += input[(((size_t)n*IH + ih)*x->in_pitch + iw)*x->in_ps + ic];
                    else {
                      const int ic4 = IC / 4, q = ic / ic4, c = ic % ic4;
                      const int r = 2 * ih + q / 2 - x->s2d_p, cc = 2 * iw + q % 2 - x->s2d_p;
                      if (r >= 0 && r < x->s2d_ih && cc >= 0 && cc < x->s2d_iw)
                        v += input[((size_t)r * x->in_pitch + cc) * x->in_ps + c];
                    }
                  }
                  int wkw = kw, wic = ic;   /* s2d == 2: direct-read weight order */
                  if (x->s2d == 2) { const int c4 = IC / 4, q = ic / c4; wkw = q / 2; wic = kw * 2 * c4 + (q % 2) * c4 + ic % c4; }
                  acc += v * ((int32_t)weight[((size_t)(kh*KW + wkw)*IC + wic)*OC + oc]
                              + filter_offset);
                }
              }
            }
            int8_t r;
            if (x->native) {   /* emulate Gemmini's store (only reached for unsupported shapes) */
                float f = __builtin_rintf((float)acc * x->gscale);
                int32_t v2 = f > 127.f ? 127 : (f < -128.f ? -128 : (int32_t)f);
                if (x->grelu && v2 < 0) v2 = 0;
                r = (int8_t)v2;
            } else
                r = (int8_t)mb_lc_rq2_scalar(mb_lc_requant_scalar(acc, mult[oc],
                                             shift[oc], output_offset, lo, hi), x);
            for (int dy = 0; dy < x->up; dy++)
              for (int dx = 0; dx < x->up; dx++)
                output[(((size_t)n*OH*x->up + oh*x->up + dy)*x->out_pitch + ow*x->up + dx)*x->out_ps + oc] = r;
          }
}

#if MB_HAVE_V
/* Requantize n int32 lanes with per-lane multiplier/shift vectors (RNU). */
static inline void mb_lc_rq_vec(const int32_t *src, int8_t *dst,
        const int32_t *m, const int32_t *sh, const uint16_t *sh16,
        int off, int lo, int hi, size_t n, const mb_lc_x_t *x)
{
    if (x->rq2) {   /* fused cat requant: second (exact integer) requant, all at e32 */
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
            a = __riscv_vsmul_vx_i32m8(a, x->m2, __RISCV_VXRM_RNU, vl);
            if (x->sh2) a = __riscv_vssra_vx_i32m8(a, (size_t)x->sh2, __RISCV_VXRM_RNU, vl);
            a = __riscv_vmax_vx_i32m8(a, x->lo2, vl);
            a = __riscv_vmin_vx_i32m8(a, x->hi2, vl);
            vint16m4_t h = __riscv_vncvt_x_x_w_i16m4(a, vl);
            __riscv_vse8_v_i8m2(dst, __riscv_vncvt_x_x_w_i8m2(h, vl), vl);
            src += vl; dst += vl; m += vl; sh += vl; n -= vl;
        }
        return;
    }
    /* vsmul.vv (RNU) at e32, then vnclip.wv (RNU, per-lane shift) does the
     * rounding right shift AND the saturating narrow to int16 in one op; the
     * clamp to [lo, hi] (inside int16) then runs at e16, so the int16
     * saturation never changes a result. 2 e32 ops instead of 5. */
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t a  = __riscv_vle32_v_i32m8(src, vl);
        vint32m8_t vm = __riscv_vle32_v_i32m8(m, vl);
        a = __riscv_vsmul_vv_i32m8(a, vm, __RISCV_VXRM_RNU, vl);
        vuint16m4_t vs = __riscv_vle16_v_u16m4(sh16, vl);
        vint16m4_t h = __riscv_vnclip_wv_i16m4(a, vs, __RISCV_VXRM_RNU, vl);
        if (off) h = __riscv_vadd_vx_i16m4(h, (int16_t)off, vl);
        h = __riscv_vmax_vx_i16m4(h, (int16_t)lo, vl);
        h = __riscv_vmin_vx_i16m4(h, (int16_t)hi, vl);
        __riscv_vse8_v_i8m2(dst, __riscv_vncvt_x_x_w_i8m2(h, vl), vl);
        src += vl; dst += vl; m += vl; sh16 += vl; sh += vl; n -= vl;
    }
}

#endif /* MB_HAVE_V */

/* Replicated per-channel tables: rep[i] = tab[c0 + i % P], i < L. */
enum { MB_LC_REP = 256 };

/* Strided byte scatter of n pixels of P bytes (src contiguous) to dst with pixel
 * stride `ds`, using the widest element (8/4/2/1 B) that divides P, ds and both
 * base addresses (misaligned vector element accesses fault). */
#if !MB_HAVE_V
/* scalar (Gemmini-only target): n chunks of P bytes, src stride ss (0 = repeat) -> dst stride ds */
static void mb_lc_scatter2(int8_t *dst, size_t ds, const int8_t *src, size_t P, size_t n, size_t ss)
{
    for (size_t p = 0; p < n; p++) __builtin_memcpy(dst + p * ds, src + p * ss, P);
}
#else
static void mb_lc_scatter2(int8_t *dst, size_t ds, const int8_t *src, size_t P, size_t n, size_t ss)
{
    /* n chunks of P bytes, src stride ss -> dst stride ds. Each chunk is moved with
     * UNIT-STRIDE vector accesses: measured on this Saturn build (racing-opt v7,
     * FireSim), strided element accesses (vlse/vsse) cost several cycles per
     * element, far more than one unit-stride access per chunk. */
    if (P <= 8 && P == (P & -P)) {
        /* tiny power-of-two chunks (s2d of 1/2/4/8-byte pixels): scalar moves */
        for (size_t p = 0; p < n; p++) {
            const int8_t *s_ = src + p * ss; int8_t *d_ = dst + p * ds;
            switch (P) {
            case 1: *d_ = *s_; break;
            case 2: __builtin_memcpy(d_, s_, 2); break;
            case 4: __builtin_memcpy(d_, s_, 4); break;
            default: __builtin_memcpy(d_, s_, 8); break;
            }
        }
        return;
    }
    if (P <= __riscv_vsetvlmax_e8m2()) {
        /* 4 independent chunks in flight: loads issue back to back into distinct
         * registers before the stores, so the load latency overlaps */
        const size_t vl = __riscv_vsetvl_e8m2(P);
        size_t p = 0;
        for (; p + 4 <= n; p += 4) {
            vint8m2_t a = __riscv_vle8_v_i8m2(src + (p + 0) * ss, vl);
            vint8m2_t b = __riscv_vle8_v_i8m2(src + (p + 1) * ss, vl);
            vint8m2_t c = __riscv_vle8_v_i8m2(src + (p + 2) * ss, vl);
            vint8m2_t d = __riscv_vle8_v_i8m2(src + (p + 3) * ss, vl);
            __riscv_vse8_v_i8m2(dst + (p + 0) * ds, a, vl);
            __riscv_vse8_v_i8m2(dst + (p + 1) * ds, b, vl);
            __riscv_vse8_v_i8m2(dst + (p + 2) * ds, c, vl);
            __riscv_vse8_v_i8m2(dst + (p + 3) * ds, d, vl);
        }
        for (; p < n; p++)
            __riscv_vse8_v_i8m2(dst + p * ds, __riscv_vle8_v_i8m2(src + p * ss, vl), vl);
        return;
    }
    for (size_t p = 0; p < n; p++) {
        const int8_t *s_ = src + p * ss; int8_t *d_ = dst + p * ds;
        for (size_t i = 0; i < P; ) {
            size_t vl = __riscv_vsetvl_e8m8(P - i);
            __riscv_vse8_v_i8m8(d_ + i, __riscv_vle8_v_i8m8(s_ + i, vl), vl);
            i += vl;
        }
    }
}
#endif /* scatter2 */
/* n pixels of P bytes: src contiguous (stride P) -> dst stride ds */
static inline void mb_lc_scatter(int8_t *dst, size_t ds, const int8_t *src, size_t P, size_t n)
{ mb_lc_scatter2(dst, ds, src, P, n, P); }

/* staging row, one per hart (the second-hart requant helper runs the same code) */
#if defined(CONFIG_SMP) && defined(CONFIG_MP_MAX_NUM_CPUS) && CONFIG_MP_MAX_NUM_CPUS > 1 && !defined(MB_UNIT_USERMODE)
#include <zephyr/kernel.h>
#define MB_LC_NH CONFIG_MP_MAX_NUM_CPUS
#define MB_LC_HART ((int)arch_proc_id())
#else
#define MB_LC_NH 1
#define MB_LC_HART 0
#endif
static int8_t mb_lc_tmp_all[MB_LC_NH][16384] __attribute__((aligned(64)));

/* Requantize rows [r0, r1) of one drained tile into NHWC output (pixel stride
 * x->out_ps, nearest upsample x->up in the store addressing). The int32 drain
 * row (pocols pixels x P channels, contiguous) is requantized as ONE flat run
 * against replicated per-channel tables, then either stored directly (dense
 * output) or scattered with strided stores. */
/* MEASURED HANG: builds that take this strided-segment-store path (vlseg/vssseg
 * e32/e64, nf 3-6) hang the fixed3 FireSim U250 bitstream before the first op
 * finishes (racing-opt v12 / v12nh, jobs 4146 and 4150), while Spike is 0 LSB and
 * the same store pattern at e32 nf=3 in isolation (MB_LC_MICRO) runs and is the
 * fastest scatter measured. Off by default until the Saturn RTL is checked. */
#ifndef MB_LC_SEGSTORE
#define MB_LC_SEGSTORE 0
#endif
#if MB_HAVE_V
/* Strided segment scatter of n pixels of P bytes (src contiguous) to pixel
 * stride ds: P = nf * w with w in {8, 4} and nf <= 8 (or two groups of nf). */
#define MB_SEG_CASE(W, NF) case NF: { \
        vuint##W##m1x##NF##_t v = __riscv_vlseg##NF##e##W##_v_u##W##m1x##NF((const void *)(s_ + p * P), vl); \
        __riscv_vssseg##NF##e##W##_v_u##W##m1x##NF((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } break;
static int mb_lc_segw(size_t P, size_t ops, const void *dst)
{
    const size_t g = ops | (size_t)(uintptr_t)dst;
    if (P % 8 == 0 && g % 8 == 0 && P / 8 <= 16) return 8;
    if (P % 4 == 0 && g % 4 == 0 && P / 4 <= 16) return 4;
    return 0;
}
static void mb_lc_seg_group(int8_t *d_, size_t ds, const int8_t *s_, size_t P, size_t n, int w, int nf)
{
    for (size_t p = 0; p < n; ) {
        size_t vl;
        if (w == 8) {
            vl = __riscv_vsetvl_e64m1(n - p);
            switch (nf) { MB_SEG_CASE(64, 2) MB_SEG_CASE(64, 3) MB_SEG_CASE(64, 4) MB_SEG_CASE(64, 5)
                          MB_SEG_CASE(64, 6) MB_SEG_CASE(64, 7) MB_SEG_CASE(64, 8)
                          default: { vuint64m1_t v = __riscv_vlse64_v_u64m1((const void *)(s_ + p * P), (ptrdiff_t)P, vl);
                                     __riscv_vsse64_v_u64m1((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } }
        } else {
            vl = __riscv_vsetvl_e32m1(n - p);
            switch (nf) { MB_SEG_CASE(32, 2) MB_SEG_CASE(32, 3) MB_SEG_CASE(32, 4) MB_SEG_CASE(32, 5)
                          MB_SEG_CASE(32, 6) MB_SEG_CASE(32, 7) MB_SEG_CASE(32, 8)
                          default: { vuint32m1_t v = __riscv_vlse32_v_u32m1((const void *)(s_ + p * P), (ptrdiff_t)P, vl);
                                     __riscv_vsse32_v_u32m1((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } }
        }
        p += vl;
    }
}
static void mb_lc_segscatter(int8_t *dst, size_t ds, const int8_t *src, size_t P, size_t n)
{
    const int w = mb_lc_segw(P, ds, dst);
    const int nf_all = (int)(P / (size_t)w);
    /* field groups of <= 8; the source of each group is the same staging row
     * read with segment stride P (vlseg needs a unit stride, so for split
     * groups use the strided variant: P bytes per pixel, group offset) */
    if (nf_all <= 8) { mb_lc_seg_group(dst, ds, src, P, n, w, nf_all); return; }
    for (int f0 = 0; f0 < nf_all; f0 += 8) {
        const int nf = nf_all - f0 < 8 ? nf_all - f0 : 8;
        /* strided segment load (stride P) of fields [f0, f0+nf) */
        int8_t *d_ = dst + (size_t)f0 * w; const int8_t *s_ = src + (size_t)f0 * w;
        for (size_t p = 0; p < n; ) {
            size_t vl;
#define MB_SEG2_CASE(W, NF) case NF: { \
        vuint##W##m1x##NF##_t v = __riscv_vlsseg##NF##e##W##_v_u##W##m1x##NF((const void *)(s_ + p * P), (ptrdiff_t)P, vl); \
        __riscv_vssseg##NF##e##W##_v_u##W##m1x##NF((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } break;
            if (w == 8) {
                vl = __riscv_vsetvl_e64m1(n - p);
                switch (nf) { MB_SEG2_CASE(64, 2) MB_SEG2_CASE(64, 3) MB_SEG2_CASE(64, 4) MB_SEG2_CASE(64, 5)
                              MB_SEG2_CASE(64, 6) MB_SEG2_CASE(64, 7) MB_SEG2_CASE(64, 8)
                              default: { vuint64m1_t v = __riscv_vlse64_v_u64m1((const void *)(s_ + p * P), (ptrdiff_t)P, vl);
                                         __riscv_vsse64_v_u64m1((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } }
            } else {
                vl = __riscv_vsetvl_e32m1(n - p);
                switch (nf) { MB_SEG2_CASE(32, 2) MB_SEG2_CASE(32, 3) MB_SEG2_CASE(32, 4) MB_SEG2_CASE(32, 5)
                              MB_SEG2_CASE(32, 6) MB_SEG2_CASE(32, 7) MB_SEG2_CASE(32, 8)
                              default: { vuint32m1_t v = __riscv_vlse32_v_u32m1((const void *)(s_ + p * P), (ptrdiff_t)P, vl);
                                         __riscv_vsse32_v_u32m1((void *)(d_ + p * ds), (ptrdiff_t)ds, v, vl); } }
            }
            p += vl;
#undef MB_SEG2_CASE
        }
    }
}
#undef MB_SEG_CASE
#endif /* MB_HAVE_V (segment scatter) */

#if !MB_HAVE_V
/* scalar requant of rows [r0, r1) of one drained tile (exact integer path; on the
 * Gemmini-only target only reached by non-native layers) */
static void mb_lc_requant_rows(const acc_t *drain, const mb_lc_tile_t *t, int r0, int r1,
        int8_t *output, int OW, int OC,
        const int32_t *mult, const int32_t *shift,
        int32_t *rep_m, int32_t *rep_s, uint16_t *rep_s16, const uint16_t *sh16, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x)
{
    (void)OW; (void)OC; (void)rep_m; (void)rep_s; (void)rep_s16; (void)sh16; (void)rep_key;
    const int P = t->pochs_, up = x->up, ops = x->out_ps;
    const size_t OWu = (size_t)x->out_pitch, n_row = (size_t)t->pocols_ * P;
    for (int r = r0; r < r1; r++) {
        const acc_t *src = drain + (size_t)r * n_row;
        const size_t oh = (size_t)(t->porow + r);
        int8_t *row_dst = output + ((oh * up) * OWu + (size_t)t->pocol * up) * ops + t->poch;
        for (int p = 0; p < t->pocols_; p++)
            for (int c = 0; c < P; c++) {
                const int8_t v = (int8_t)mb_lc_rq2_scalar(mb_lc_requant_scalar(src[(size_t)p * P + c],
                                     mult[t->poch + c], shift[t->poch + c], off, lo, hi), x);
                for (int dy = 0; dy < up; dy++)
                    for (int dx = 0; dx < up; dx++)
                        row_dst[(((size_t)dy * OWu) + (size_t)p * up + dx) * ops + c] = v;
            }
    }
}
#else
/* One requant step on vl lanes, multiplier/shift vectors resident (vm, vs).
 * No rq2: vsmul.vv (RNU) -> vnclip.wv (RNU rounding shift + saturate to int16)
 * -> vnclip.wx 0 (saturate to int8) -> vmax lo [-> vmin hi if hi < 127]: the
 * int16/int8 saturations cannot change a value inside [lo, hi] (+offset == 0
 * path; a nonzero output_offset is added at e16 before the narrow).
 * rq2 (fused cat requant): clamp at e32, then the second integer requant. */
static inline vint8m2_t mb_lc_rq_step(vint32m8_t a, vint32m8_t vm, vuint16m4_t vs,
        int off, int lo, int hi, const mb_lc_x_t *x, size_t vl)
{
    a = __riscv_vsmul_vv_i32m8(a, vm, __RISCV_VXRM_RNU, vl);
    if (x->rq2) {
        vint16m4_t h0 = __riscv_vnclip_wv_i16m4(a, vs, __RISCV_VXRM_RNU, vl);
        if (off) h0 = __riscv_vadd_vx_i16m4(h0, (int16_t)off, vl);
        h0 = __riscv_vmin_vx_i16m4(__riscv_vmax_vx_i16m4(h0, (int16_t)lo, vl), (int16_t)hi, vl);
        a = __riscv_vwadd_vx_i32m8(h0, 0, vl);
        a = __riscv_vsmul_vx_i32m8(a, x->m2, __RISCV_VXRM_RNU, vl);
        if (x->sh2) a = __riscv_vssra_vx_i32m8(a, (size_t)x->sh2, __RISCV_VXRM_RNU, vl);
        a = __riscv_vmax_vx_i32m8(a, x->lo2, vl);
        a = __riscv_vmin_vx_i32m8(a, x->hi2, vl);
        return __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(a, vl), vl);
    }
    vint16m4_t h = __riscv_vnclip_wv_i16m4(a, vs, __RISCV_VXRM_RNU, vl);
    if (off) h = __riscv_vadd_vx_i16m4(h, (int16_t)off, vl);
    vint8m2_t b = __riscv_vnclip_wx_i8m2(h, 0, __RISCV_VXRM_RNU, vl);
    if (lo > -128) b = __riscv_vmax_vx_i8m2(b, (int8_t)lo, vl);
    if (hi < 127) b = __riscv_vmin_vx_i8m2(b, (int8_t)hi, vl);
    return b;
}

/* Requantize rows [r0, r1) of one drained tile (pocols pixels x P channels of
 * int32, contiguous) into NHWC output with pixel stride x->out_ps and a nearest
 * upsample x->up in the store addressing. The per-channel multiplier / shift
 * vectors are loaded ONCE per call (replicated to a whole number of pixels per
 * vector) and stay in registers; every store goes straight to its destination
 * (unit-stride, no staging copy: a dependent load->store pair per small chunk
 * is latency-bound on this vector unit). */
static void mb_lc_requant_rows(const acc_t *drain, const mb_lc_tile_t *t, int r0, int r1,
        int8_t *output, int OW, int OC,
        const int32_t *mult, const int32_t *shift,
        int32_t *rep_m, int32_t *rep_s, uint16_t *rep_s16, const uint16_t *sh16, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x)
{
    (void)rep_s;
    const int P = t->pochs_;
    const int up = x->up, ops = x->out_ps;
    const size_t OWu = (size_t)x->out_pitch;   /* output buffer pitch (pixels, full res) */
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    const int dense = (up == 1 && P == OC && ops == OC);
    const size_t n_row = (size_t)t->pocols_ * P;
    if ((size_t)P <= vlmax) {
        /* L = whole pixels per vector (dense) or one pixel (scatter) */
        const size_t L = dense ? (vlmax / (size_t)P) * (size_t)P : (size_t)P;
        if (*rep_key != t->poch * 4096 + (int)L) {
            for (size_t i = 0; i < L; i++) {
                rep_m[i] = mult[t->poch + i % P];
                rep_s16[i] = sh16[t->poch + i % P];
            }
            *rep_key = t->poch * 4096 + (int)L;
        }
        size_t vlL = __riscv_vsetvl_e32m8(L);
        const vint32m8_t vm = __riscv_vle32_v_i32m8(rep_m, vlL);
        const vuint16m4_t vs = __riscv_vle16_v_u16m4(rep_s16, vlL);
        /* staging-row vectors (whole pixels per vector) for the segment path */
        const size_t L2 = (vlmax / (size_t)P) * (size_t)P;
        static int32_t rep_m2_all[MB_LC_NH][256]; static uint16_t rep_s2_all[MB_LC_NH][256];
        static int rep2_key_all[MB_LC_NH];   /* 0 never matches: the key includes the mult pointer */
        const int hh = MB_LC_HART;
        int32_t *rep_m2 = rep_m2_all[hh]; uint16_t *rep_s2 = rep_s2_all[hh];
        int8_t *mb_lc_tmp = mb_lc_tmp_all[hh];
        int rep2_key = rep2_key_all[hh];
        if (!dense && rep2_key != t->poch * 4096 + (int)L2 + (int)(uintptr_t)mult) {
            for (size_t i = 0; i < L2; i++) {
                rep_m2[i] = mult[t->poch + i % P];
                rep_s2[i] = sh16[t->poch + i % P];
            }
            rep2_key = t->poch * 4096 + (int)L2 + (int)(uintptr_t)mult;
            rep2_key_all[hh] = rep2_key;
        }
        size_t vlL2 = __riscv_vsetvl_e32m8(L2);
        const vint32m8_t vm2 = dense ? vm : __riscv_vle32_v_i32m8(rep_m2, vlL2);
        const vuint16m4_t vs2 = dense ? vs : __riscv_vle16_v_u16m4(rep_s2, vlL2);
        for (int r = r0; r < r1; r++) {
            const acc_t *src = drain + (size_t)r * n_row;
            const size_t oh = (size_t)(t->porow + r);
            int8_t *row_dst = output + ((oh * up) * OWu + (size_t)t->pocol * up) * ops + t->poch;
            if (dense) {
                for (size_t i = 0; i < n_row; ) {
                    size_t vl = __riscv_vsetvl_e32m8(n_row - i < L ? n_row - i : L);
                    vint8m2_t b = mb_lc_rq_step(__riscv_vle32_v_i32m8(src + i, vl), vm, vs,
                                                off, lo, hi, x, vl);
                    __riscv_vse8_v_i8m2(row_dst + i, b, vl);
                    i += vl;
                }
            } else if (MB_LC_SEGSTORE && mb_lc_segw(P, ops, row_dst)) {
                /* requant the row flat (resident vectors) into a contiguous
                 * staging row, then scatter it with strided SEGMENT stores
                 * (one instruction moves vl whole pixels; measured fastest of
                 * the store patterns on this Saturn build, MB_LC_MICRO) */
                for (size_t i = 0; i < n_row; ) {
                    size_t vl = __riscv_vsetvl_e32m8(n_row - i < L2 ? n_row - i : L2);
                    vint8m2_t b = mb_lc_rq_step(__riscv_vle32_v_i32m8(src + i, vl), vm2, vs2,
                                                off, lo, hi, x, vl);
                    __riscv_vse8_v_i8m2(mb_lc_tmp + i, b, vl);
                    i += vl;
                }
                for (int dy = 0; dy < up; dy++)
                    for (int dx = 0; dx < up; dx++)
                        mb_lc_segscatter(row_dst + ((size_t)dy * OWu + dx) * ops, (size_t)up * ops,
                                         mb_lc_tmp, (size_t)P, (size_t)t->pocols_);
            } else {
                const size_t vl = __riscv_vsetvl_e32m8((size_t)P);
                for (int p = 0; p < t->pocols_; p++) {
                    vint8m2_t b = mb_lc_rq_step(__riscv_vle32_v_i32m8(src + (size_t)p * P, vl),
                                                vm, vs, off, lo, hi, x, vl);
                    int8_t *d = row_dst + (size_t)p * up * ops;
                    __riscv_vse8_v_i8m2(d, b, vl);
                    for (int dy = 0; dy < up; dy++)
                        for (int dx = 0; dx < up; dx++)
                            if (dy || dx) __riscv_vse8_v_i8m2(d + ((size_t)dy * OWu + dx) * ops, b, vl);
                }
            }
        }
        return;
    }
    /* P > VLMAX(e32m8) (OC > 64 at VLEN 256): per pixel, channel blocks of VLMAX */
    for (int r = r0; r < r1; r++) {
        const acc_t *src = drain + (size_t)r * n_row;
        const size_t oh = (size_t)(t->porow + r);
        int8_t *row_dst = output + ((oh * up) * OWu + (size_t)t->pocol * up) * ops + t->poch;
        for (int c0 = 0; c0 < P; ) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t)(P - c0));
            const vint32m8_t vm = __riscv_vle32_v_i32m8(mult + t->poch + c0, vl);
            const vuint16m4_t vs = __riscv_vle16_v_u16m4(sh16 + t->poch + c0, vl);
            for (int p = 0; p < t->pocols_; p++) {
                vint8m2_t b = mb_lc_rq_step(__riscv_vle32_v_i32m8(src + (size_t)p * P + c0, vl),
                                            vm, vs, off, lo, hi, x, vl);
                for (int dy = 0; dy < up; dy++)
                    for (int dx = 0; dx < up; dx++)
                        __riscv_vse8_v_i8m2(row_dst + (((size_t)dy * OWu) + (size_t)p * up + dx) * ops + c0, b, vl);
            }
            c0 += (int)vl;
        }
    }
}

#endif /* requant_rows */

static inline void mb_lc_requant_tile(const acc_t *drain, const mb_lc_tile_t *t,
        int8_t *output, int OW, int OC,
        const int32_t *mult, const int32_t *shift,
        int32_t *rep_m, int32_t *rep_s, uint16_t *rep_s16, const uint16_t *sh16, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x)
{
    mb_lc_requant_rows(drain, t, 0, t->porows_, output, OW, OC, mult, shift,
                       rep_m, rep_s, rep_s16, sh16, rep_key, off, lo, hi, x);
}

/* ---------------------------------------------------------------------------
 * PATH B (stride-1 convs and 1x1): the conv as KH chained matmuls on Gemmini's
 * hardware matmul loop (loop_ws), the A operand read STRAIGHT out of a
 * zero-padded NHWC copy of the input by the DMA -- no im2col anywhere.
 *
 * For stride 1, output pixel (oh, ow) and kernel row kh need the KW*IC bytes
 * starting at padded (oh+kh, ow): a CONTIGUOUS run in NHWC. Indexing output
 * pixels on a "virtual" row of Wp = IW+2PW columns (q = oh*Wp + ow; the
 * PW*2 columns ow >= OW are computed and discarded), row q of A for kernel row
 * kh starts at pad + (q + kh*Wp)*IC with stride IC: one affine matrix, so
 * one loop_ws per (row tile, col tile, kh, K chunk) accumulates in the
 * accumulator (D = bias on the first, C = int32 full-width on the last), like
 * gemmini.h's tiled_matmul_outer with its K loop split by kernel row.
 * Shape efficiency: K = KW*IC (padded to 16 once per kh, not per IC), I =
 * OH*Wp (all pixels, no per-row padding to 16) -- higher than loop_conv's for
 * narrow images (OW 10/20) and odd channel counts (IC 36/72).
 * The pad copy is RVV row copies (no gather); the drain is loop_ws's native
 * full_C int32 mvout; requant is the same RVV integer epilogue.
 * ------------------------------------------------------------------------ */
#ifndef MB_MM_PAD_BYTES
#define MB_MM_PAD_BYTES (512 * 1024)
#endif
#ifndef MB_MM_DRAIN_ELEMS
#define MB_MM_DRAIN_ELEMS (64 * 1024)      /* int32, per buffer */
#endif
static elem_t mb_mm_pad[MB_MM_PAD_BYTES] __attribute__((aligned(64)));
static acc_t mb_mm_drain[2][MB_MM_DRAIN_ELEMS] __attribute__((aligned(64)));

#if !MB_HAVE_V
static void mb_mm_copy(int8_t *d, const int8_t *s, size_t n) { __builtin_memcpy(d, s, n); }
static void mb_mm_zero(int8_t *d, size_t n) { __builtin_memset(d, 0, n); }
#else
static void mb_mm_copy(int8_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
        d += vl; s += vl; n -= vl;
    }
}
static void mb_mm_zero(int8_t *d, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vmv_v_x_i8m8(0, vl), vl);
        d += vl; n -= vl;
    }
}
#endif

static int mb_mm_ok(int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW,
                    int PH, int PW)
{
    if (SH != 1 || SW != 1) return 0;
    const size_t Wp = (size_t)IW + 2 * PW;
    const size_t padb = ((size_t)IH + 2 * PH + 1) * Wp * IC + (size_t)KW * IC;
    if (padb > MB_MM_PAD_BYTES) return 0;
    if ((size_t)Wp * OC > MB_MM_DRAIN_ELEMS) return 0;   /* at least one virtual row */
    return 1;
}

/* drain rows [q0, q0+rows) of the virtual output (stride OC int32) -> NHWC out */
static void mb_mm_requant(const acc_t *drain, int q0, int rows, int Wp, int OW, int OC,
        int8_t *output, const int32_t *mult, const int32_t *shift, const uint16_t *sh16,
        int32_t *rep_m, int32_t *rep_s, uint16_t *rep_s16, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x)
{
    /* walk virtual rows segment by segment: each run of valid pixels within one
     * output row is an mb_lc_tile_t of 1 row, so the tile requant is reused. */
    int q = q0;
    const int qe = q0 + rows;
    while (q < qe) {
        const int oh = q / Wp, ow = q % Wp;
        int run = Wp - ow; if (run > qe - q) run = qe - q;
        int valid = OW - ow; if (valid > run) valid = run;
        if (valid > 0) {
            mb_lc_tile_t t = { oh, ow, 0, 1, valid, OC };
            mb_lc_requant_tile(drain + (size_t)(q - q0) * OC, &t, output, OW, OC, mult, shift,
                               rep_m, rep_s, rep_s16, sh16, rep_key, off, lo, hi, x);
        }
        q += run;
    }
}

/* ---------------------------------------------------------------------------
 * Second-hart requant helper (racing-opt). On the dual-hart SoC the model runs
 * on one hart and the other hart (with its own Saturn) is idle. A worker thread
 * pinned to the other CPU takes the second half of every row tile's
 * requant, so both vector units requantize while hart 1's Gemmini computes.
 * Spin handshake on two sequence numbers with fences (no scheduler on the
 * critical path). Only built when the kernel TU sees CONFIG_SMP with >1 CPU
 * (FireSim overlay); single-hart builds (the spike verify harness) take the
 * one-hart path, which computes identical bytes (requant is per element).
 * Disable with -DMB_RQ_NO_HELPER.
 * ------------------------------------------------------------------------ */
#if defined(CONFIG_SMP) && defined(CONFIG_MP_MAX_NUM_CPUS) && CONFIG_MP_MAX_NUM_CPUS > 1 \
    && !defined(MB_RQ_NO_HELPER) && !defined(MB_UNIT_USERMODE) && MB_HAVE_V
#define MB_RQ_HELPER 1
#include <zephyr/kernel.h>
typedef struct {
    const acc_t *drain; int q0, rows, Wp, OW, OC; int8_t *output;
    const int32_t *mult, *shift; const uint16_t *sh16;
    int off, lo, hi; mb_lc_x_t x;
} mb_rq_job_t;
static mb_rq_job_t mb_rq_job;
static volatile unsigned long mb_rq_seq, mb_rq_done;
static volatile int mb_rq_alive;
static int mb_rq_started, mb_rq_ok;
K_THREAD_STACK_DEFINE(mb_rq_stack, 4096);
static struct k_thread mb_rq_thread;
static void mb_mm_requant(const acc_t *drain, int q0, int rows, int Wp, int OW, int OC,
        int8_t *output, const int32_t *mult, const int32_t *shift, const uint16_t *sh16,
        int32_t *rep_m, int32_t *rep_s, uint16_t *rep_s16, int *rep_key,
        int off, int lo, int hi, const mb_lc_x_t *x);
static void mb_rq_worker(void *a, void *b, void *c)
{
    (void)a; (void)b; (void)c;
    static int32_t wm[MB_LC_REP], ws[MB_LC_REP];
    static uint16_t ws16[MB_LC_REP];
    unsigned long seen = 0;
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");
    mb_rq_alive = 1;
    __asm__ volatile("fence rw, rw" ::: "memory");
    for (;;) {
        while (mb_rq_seq == seen) { }
        __asm__ volatile("fence rw, rw" ::: "memory");
        seen = mb_rq_seq;
        int key = -1;
        mb_rq_job_t *j = &mb_rq_job;
        mb_mm_requant(j->drain, j->q0, j->rows, j->Wp, j->OW, j->OC, j->output, j->mult,
                      j->shift, j->sh16, wm, ws, ws16, &key, j->off, j->lo, j->hi, &j->x);
        __asm__ volatile("fence rw, rw" ::: "memory");
        mb_rq_done = seen;
    }
}
void arch_sched_broadcast_ipi(void);
static inline unsigned long mb_rq_cycles(void)
{ unsigned long c; __asm__ volatile("rdcycle %0" : "=r"(c)); return c; }
/* Start the worker once; returns whether it is running. The thread is made
 * ready on CPU 0 and an IPI is sent explicitly (the model thread never passes
 * a scheduling point, so a deferred IPI would never go out and a tickless CPU 0
 * would sleep through it). If the worker has not checked in within ~2 M cycles
 * the helper is disabled and everything stays on this hart. */
static inline int mb_rq_start(void)
{
    if (mb_rq_started) return mb_rq_ok;
    mb_rq_started = 1;
    /* the worker goes on the OTHER hart (the harness tries to pin main to hart
     * 1, but Zephyr refuses to re-pin a running thread under PIN_ONLY, so main
     * usually stays on the boot hart 0) */
    const int other = arch_proc_id() == 0 ? 1 : 0;
    k_tid_t t = k_thread_create(&mb_rq_thread, mb_rq_stack, K_THREAD_STACK_SIZEOF(mb_rq_stack),
                                mb_rq_worker, NULL, NULL, NULL, K_PRIO_COOP(2), 0, K_FOREVER);
    k_thread_cpu_pin(t, other);
    k_thread_start(t);
    arch_sched_broadcast_ipi();
    const unsigned long t0 = mb_rq_cycles();
    while (!mb_rq_alive && mb_rq_cycles() - t0 < 2000000UL) { }
    __asm__ volatile("fence rw, rw" ::: "memory");
    mb_rq_ok = mb_rq_alive;
    return mb_rq_ok;
}
static inline void mb_rq_post(const mb_rq_job_t *job)
{
    mb_rq_job = *job;
    __asm__ volatile("fence rw, rw" ::: "memory");
    mb_rq_seq = mb_rq_seq + 1;
}
static inline void mb_rq_wait(void)
{
    while (mb_rq_done != mb_rq_seq) { }
    __asm__ volatile("fence rw, rw" ::: "memory");
}
#endif

/* ---- racing-opt round 3: path C, a software-issued implicit-GEMM conv (native scaling) ----
 * For stride-1 KHxKW convs over a zero-ring (or unpadded) NHWC input, native scaling only.
 * The input rows of an output-row tile are moved into the scratchpad ONCE, as nC channel
 * planes of 16 (plane c, row p = channels [16c, 16c+16) of virtual input pixel p), and every
 * kernel tap (kh, kw) reads its A operand at the row offset kh*Wp + kw of the same planes:
 * no per-kernel-row re-read of the input from DRAM (loop_ws reads A once per kernel row,
 * which made OC <= 16 layers DMA bound). Weights stay resident (one 16x16 block per
 * (tap, channel block, OC block), preloaded once per tile and reused across its rows),
 * the bias is mvin'ed into the accumulator, and the accumulator is drained by explicit
 * scaled int8 mvouts. Those can target any pixel stride, so a nearest-neighbour 2x upsample
 * into a concat buffer is 4 strided mvouts of the same accumulator rows (no RVV scatter),
 * and the virtual columns past OW are never stored (no ring re-zero).
 * Double-buffered: tiles alternate scratchpad and accumulator halves; the next tile's
 * input mvins are interleaved with the current tile's compute. Returns 0 if the layer
 * does not fit (caller falls back to loop_ws). */
#define MB_PC_ACC(r)  ((uint32_t)(1u << 31) | (uint32_t)(r))
#define MB_PC_ACCUM   ((uint32_t)(1u << 30))
typedef struct { const int8_t *src; uint32_t sp; uint16_t cols, rows; } mb_pc_ld_t;
static mb_pc_ld_t mb_pc_lds[2][4096];

/* Path C geometry. Stride 1: one plane per 16-channel block, plane row p = virtual input
 * pixel p (pitch Wv = in_pitch), tap (kh, kw) at row offset kh*Wv + kw. Stride 2 (an s2d
 * conv, original KxK/s2 with K = 2*KH-1): four parity planes (dy, dx) per channel block,
 * loaded by the DMA with a 2-pixel source stride (the space-to-depth is done by the mvin),
 * plane row (r, j) = padded source pixel (2r + dy, 2j + dx), pitch Wv = OW + (K-1)/2; tap
 * (kh, kw) reads plane (kh&1, kw&1) at offset (kh>>1)*Wv + (kw>>1). */
typedef struct {
    int s2, K, Wv, nC, nJ, nP, R, Pl, halo_rows;
    uint32_t plb[2][256];
} mb_pc_geo_t;

static uint32_t mb_pc_wbase;   /* first scratchpad row of the resident weights */
static int mb_pc_plan(mb_pc_geo_t *g, int R, int OH, uint32_t wrows)
{
    /* bank layout (one read port per bank: the preload of a weight block and the compute
     * reading A must not share a bank, nor should the next tile's mvins and the current
     * tile's computes): weights at the top of the scratchpad (bank 3, spilling down),
     * input buffer 0 in bank 0 and buffer 1 in bank 1 when one buffer fits a bank,
     * otherwise packed upward without straddling banks. */
    const int rows = R < OH ? R : OH;
    int Pl = (rows + g->halo_rows) * g->Wv + (g->s2 ? 0 : g->K - 1);
    Pl = (Pl + 16 + 15) / 16 * 16;
    if (Pl > BANK_ROWS || g->nP > 256) return 0;
    const uint32_t top = (uint32_t)BANK_NUM * BANK_ROWS;
    const uint32_t wb = (top - (wrows + 15) / 16 * 16) / 16 * 16;
    if ((uint32_t)g->nP * Pl <= BANK_ROWS && wb >= 2 * BANK_ROWS) {
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < g->nP; c++) g->plb[b][c] = (uint32_t)b * BANK_ROWS + (uint32_t)c * Pl;
    } else {
        uint32_t at = 0;
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < g->nP; c++) {
                if (at / BANK_ROWS != (at + Pl - 1) / BANK_ROWS) at = (at / BANK_ROWS + 1) * BANK_ROWS;
                g->plb[b][c] = at; at += Pl;
            }
        if (at > wb) return 0;
    }
    if ((size_t)g->nJ * ((size_t)(rows * g->Wv + 15) / 16) * 16 > ACC_ROWS / 2) return 0;
    g->R = R; g->Pl = Pl; mb_pc_wbase = wb;
    return 1;
}

/* LOOP_WS_CONFIG_SPAD_AB writes the A-start / B-end registers of the loop slot being
 * configured, and plain loop_ws calls (spad id 0) use them: put both slots back to their
 * reset values (slot i: A at i*half, B ending at (i+1)*half; which slot gets which does not
 * matter as long as they differ) with two 1-block loops that load / store nothing. */
static void mb_pc_restore_slots(void)
{
    const uint32_t hs = (uint32_t)BANK_NUM * BANK_ROWS / 2;
    for (int s_ = 0; s_ < 2; s_++) {
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)15 << 32) | ((uint64_t)15 << 16) | 15,
                                 ((uint64_t)1 << 32) | ((uint64_t)1 << 16) | 1, k_LOOP_WS_CONFIG_BOUNDS);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_ADDRS_AB);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_ADDRS_DC);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_STRIDES_AB);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_STRIDES_DC);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (uint64_t)(s_ * hs), (uint64_t)((s_ + 1) * hs), 24);
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, ((uint64_t)1 << 3) | ((uint64_t)1 << 4), k_LOOP_WS);
    }
}

static int mb_pc_conv(const int8_t *input, const int8_t *weight, const int32_t *bias,
        int8_t *output, int IC, int IH, int IW, int OC, int KH, int KW, int PH, int PW,
        const mb_lc_x_t *x)
{
    const int OH = IH + 2 * PH - KH + 1, OW = IW + 2 * PW - KW + 1;
    const int up = x->up;
    static mb_pc_geo_t g;
    g.s2 = x->s2d ? 1 : 0;
    int C, K, PO;                       /* channels per tap, original kernel, original pad */
    if (g.s2) {
        if (KH != KW || PH || PW || IC % 4 || !x->in_halo || x->s2d_p != 1) return 0;
        C = IC / 4; K = 2 * KH - 1; PO = 1;
        g.Wv = OW + (K - 1) / 2;
        if (2 * (g.Wv - 1) + 1 > x->in_pitch - 1) return 0;   /* stay inside the ring row */
        g.halo_rows = (K - 1) / 2;
    } else {
        if (!(PH == 0 && PW == 0) && !x->in_halo) return 0;
        C = IC; K = KH; PO = PH;
        g.Wv = x->in_pitch; g.halo_rows = KH - 1;
    }
    g.K = K;
    const int KWo = g.s2 ? K : KW, T = (g.s2 ? K : KH) * KWo;
    g.nC = (C + 15) / 16; g.nJ = (OC + 15) / 16; g.nP = (g.s2 ? 4 : 1) * g.nC;
    const int nC = g.nC, nJ = g.nJ, NB = T * nC, Wv = g.Wv;
    const uint32_t wrows = (uint32_t)NB * nJ * 16;
    if (wrows > (uint32_t)BANK_NUM * BANK_ROWS / 2) return 0;
    int R = (ACC_ROWS / 2) / (nJ * 16) * 16 / Wv;
    if (R < 1) return 0;
    if (R > OH) R = OH;
    while (R >= 1 && !mb_pc_plan(&g, R, OH, wrows)) R--;
    if (R < 1) return 0;
    const int nT = (OH + R - 1) / R;
    if (g.s2 ? g.nP * (R + g.halo_rows) * ((Wv + 15) / 16) > 4096 : g.nP * (g.Pl / 16) > 4096) return 0;
#ifdef MB_LC_PROF
    unsigned long _p0 = mb_lc_rdcycle(), _pw;
#endif
    /* padded origin of the (original) input */
    const elem_t *A0 = g.s2 ? input - ((size_t)PO * x->in_pitch + PO) * x->in_ps
                            : input - ((size_t)PH * x->in_pitch + PW) * x->in_ps;
    const int act = x->grelu ? RELU : NO_ACTIVATION;
    gemmini_extended_config_ex(WEIGHT_STATIONARY, act & 3, 0, 1, false, false);
    {
        union { float f; uint32_t u; } gsb = { x->gscale };
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)(act & 3) << 2) | CONFIG_ST,
                                 ((uint64_t)gsb.u << 32) | (uint32_t)((size_t)up * x->out_ps), k_CONFIG);
    }
    gemmini_extended3_config_ld((size_t)x->in_ps * (g.s2 ? 2 : 1), MVIN_SCALE_IDENTITY, false, 0);
    gemmini_extended3_config_ld((size_t)OC, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);
    /* resident weights: block (t, c, j), t = kh*KWo + kw of the (original) kernel */
    for (int t = 0; t < T; t++) {
        const int kh = t / KWo, kw = t % KWo;
        size_t wrow;   /* first weight row of tap t */
        if (!g.s2) wrow = (size_t)t * IC;
        else {
            const int kh2 = kh >> 1, dy = kh & 1, kw2 = kw >> 1, dx = kw & 1;
            wrow = (x->s2d == 2)
                ? ((((size_t)kh2 * 2 + dy) * KW + kw2) * 2 + dx) * C     /* (kh', dy, kw', dx, c) */
                : ((size_t)kh2 * KW + kw2) * IC + (size_t)(dy * 2 + dx) * C;   /* (kh', kw', q, c) */
        }
        for (int c = 0; c < nC; c++)
            for (int j = 0; j < nJ; j++) {
                const int Kc = C - 16 * c < 16 ? C - 16 * c : 16, Jc = OC - 16 * j < 16 ? OC - 16 * j : 16;
                gemmini_extended_mvin2(weight + (wrow + 16 * c) * OC + 16 * j,
                                       mb_pc_wbase + (uint32_t)(((t * nC + c) * nJ + j) * 16), Jc, Kc);
            }
    }
    int nld[2] = {0, 0};
#define MB_PC_MKLD(TT, B) do {                                                          \
        const int _oh0 = (TT) * R, _rows = OH - _oh0 < R ? OH - _oh0 : R;              \
        int _n = 0;                                                                     \
        if (!g.s2) {                                                                    \
            const int _np = (_rows + KH - 1) * Wv + (KW - 1);                           \
            for (int c = 0; c < nC; c++) {                                              \
                const int Kc = C - 16 * c < 16 ? C - 16 * c : 16;                       \
                for (int p = 0; p < _np; p += 16) {                                     \
                    mb_pc_ld_t *L = &mb_pc_lds[B][_n++];                                \
                    L->src = A0 + ((size_t)_oh0 * Wv + p) * x->in_ps + 16 * c;          \
                    L->sp = g.plb[B][c] + p; L->cols = Kc;                              \
                    L->rows = _np - p < 16 ? _np - p : 16;                              \
                }                                                                       \
            }                                                                           \
        } else {                                                                        \
            const int _pr = _rows + g.halo_rows;                                        \
            for (int q = 0; q < 4; q++)                                                 \
                for (int c = 0; c < nC; c++) {                                          \
                    const int Kc = C - 16 * c < 16 ? C - 16 * c : 16;                   \
                    for (int rr = 0; rr < _pr; rr++)                                    \
                        for (int j = 0; j < Wv; j += 16) {                              \
                            mb_pc_ld_t *L = &mb_pc_lds[B][_n++];                        \
                            L->src = A0 + ((size_t)(2 * (_oh0 + rr) + q / 2) * x->in_pitch \
                                           + 2 * j + q % 2) * x->in_ps + 16 * c;        \
                            L->sp = g.plb[B][q * nC + c] + rr * Wv + j; L->cols = Kc;   \
                            L->rows = Wv - j < 16 ? Wv - j : 16;                        \
                        }                                                               \
                }                                                                       \
        }                                                                               \
        nld[B] = _n;                                                                    \
    } while (0)
    MB_PC_MKLD(0, 0);
    for (int n = 0; n < nld[0]; n++) {
        const mb_pc_ld_t *L = &mb_pc_lds[0][n];
        gemmini_extended_mvin(L->src, L->sp, L->cols, L->rows);
    }
    /* path C2: each (tap, channel block) step is one HARDWARE loop_ws (LoopMatmul) with
     * K = 1 over this tile's rows: A from the plane at the tap offset, B = the resident
     * weight blocks (LOOP_WS_CONFIG_SPAD_AB; ldA / ldB marked done, rs2 bits 3/4), bias as D
     * on the first step, accumulating in the accumulator half the loop unit is on. The CPU
     * issues 7 words per step instead of 2 per 16x16 block (software issue measured 22-29
     * cycles per block, job 4182). Output: (a) direct: the last step's loop stores the
     * tile straight into the output (virtual pitch == output pitch, up 1); its C != 0 also
     * advances the loop unit's accumulator half (double buffering); (b) otherwise every step
     * has C = 0, the tile is drained by explicit scaled mvouts (strided, upsampled) from the
     * known half, and a 1-block dummy loop with C != 0 then advances the half. */
    const int direct = (!g.s2 && up == 1 && x->out_pitch == Wv);
    static int8_t mb_pc_dummy[DIM * DIM] __attribute__((aligned(64)));
    static const int8_t mb_pc_zero[DIM * DIM] __attribute__((aligned(64)));
    static int32_t mb_pc_pat[DIM] __attribute__((aligned(64)));
    static int32_t mb_pc_probe[2][DIM] __attribute__((aligned(64)));
    static int32_t mb_pc_seq;
    const uint32_t zblk = mb_pc_wbase - 16;     /* 16 zero rows just below the weights */
/* ldA / ldB are marked done (rs2 bits 3/4); ldD is NEVER marked done: with D = 0 it issues
 * nothing, but its firing is what advances its accumulator-half register (LoopMatmul.scala
 * ld_d_addr_start), which must stay in step with ex / stC (FireSim job: skipping it put the
 * next bias load in the wrong half, 131 LSB) */
#define MB_PC_LOOP(I_, J_, PI_, PJ_, PK_, ASP, BEND, D_, C_, CSTR, ACCUM, SKIPD) do {          \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)(PK_) << 32) | ((uint64_t)(PJ_) << 16) | (uint64_t)(PI_), \
                                 ((uint64_t)1 << 32) | ((uint64_t)(J_) << 16) | (uint64_t)(I_), k_LOOP_WS_CONFIG_BOUNDS); \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_ADDRS_AB);                 \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (uint64_t)(uintptr_t)(D_), (uint64_t)(uintptr_t)(C_), k_LOOP_WS_CONFIG_ADDRS_DC); \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, 0, k_LOOP_WS_CONFIG_STRIDES_AB);               \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, (uint64_t)(CSTR), k_LOOP_WS_CONFIG_STRIDES_DC); \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (uint64_t)(ASP), (uint64_t)(BEND), 24);           \
        ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)(act & 3) << 8) | (uint64_t)(ACCUM),   \
                                 ((uint64_t)1 << 3) | ((uint64_t)1 << 4), k_LOOP_WS); (void)(SKIPD); \
    } while (0)
    gemmini_extended3_config_ld(16, MVIN_SCALE_IDENTITY, false, 1);   /* weights are in; zero block rows are 16 B */
    gemmini_extended_mvin2(mb_pc_zero, zblk, 16, 16);
    uint32_t half = 0;
    if (!direct) {
        /* which accumulator half is the loop unit on? bias-only loop (A = zero rows) with
         * a fresh pattern as D, C = 0 (no advance), then read both candidates back */
        mb_pc_seq++;
        for (int c = 0; c < DIM; c++) mb_pc_pat[c] = mb_pc_seq * 64 + c + 1;
        gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);
        MB_PC_LOOP(1, 1, 15, 0, 0, zblk, zblk + 16, mb_pc_pat, 0, 0, 1, 0);
        for (int hh = 0; hh < 2; hh++)
            gemmini_extended_mvout(mb_pc_probe[hh], (uint32_t)(1u << 31) | (1u << 29) | (uint32_t)(hh * (ACC_ROWS / 2)), DIM, 1);
        gemmini_fence();
        const int m0 = !__builtin_memcmp(mb_pc_probe[0], mb_pc_pat, sizeof(mb_pc_pat));
        const int m1 = !__builtin_memcmp(mb_pc_probe[1], mb_pc_pat, sizeof(mb_pc_pat));
#ifdef MB_UNIT_DEBUG
        printf("pc probe: pat %d %d | h0 %d %d | h1 %d %d\n", (int)mb_pc_pat[0], (int)mb_pc_pat[1],
               (int)mb_pc_probe[0][0], (int)mb_pc_probe[0][1], (int)mb_pc_probe[1][0], (int)mb_pc_probe[1][1]);
#endif
        if (m0 == m1) {     /* cannot tell: give up (caller falls back to loop_ws) */
            mb_pc_restore_slots();
            return 0;
        }
        half = m1;
    }
    for (int tt = 0; tt < nT; tt++) {
        const int b = tt & 1, nb = b ^ 1;
        const int oh0 = tt * R, rows = OH - oh0 < R ? OH - oh0 : R;
        const int Iv = rows * Wv, Ib = (Iv + 15) / 16;
        int ld_next = 0, ld_total = 0;
        if (tt + 1 < nT) { MB_PC_MKLD(tt + 1, nb); ld_total = nld[nb]; }
        const int ld_per = (ld_total + NB - 1) / NB;
        for (int kb = 0; kb < NB; kb++) {
            const int t = kb / nC, c = kb % nC, kh = t / KWo, kw = t % KWo;
            const int Kc = C - 16 * c < 16 ? C - 16 * c : 16;
            const uint32_t abase = g.s2
                ? g.plb[b][((kh & 1) * 2 + (kw & 1)) * nC + c] + (uint32_t)((kh >> 1) * Wv + (kw >> 1))
                : g.plb[b][c] + (uint32_t)(kh * Wv + kw);
            const uint32_t bend = mb_pc_wbase + (uint32_t)(((t * nC + c) * nJ + nJ) * 16);
            const int first = (kb == 0), last = (kb == NB - 1);
            const void *D = (first && bias) ? (const void *)bias : NULL;
            void *Cp = (last && direct) ? (void *)(output + (size_t)oh0 * Wv * x->out_ps) : NULL;
            /* accumulate onto the loaded bias (first step) or the previous steps */
            MB_PC_LOOP(Ib, nJ, Ib * 16 - Iv, nJ * 16 - OC, 16 - Kc, abase, bend, D, Cp,
                       x->out_ps, (!first || D != NULL), D == NULL);
            for (int n = 0; n < ld_per && ld_next < ld_total; n++, ld_next++) {
                const mb_pc_ld_t *L = &mb_pc_lds[nb][ld_next];
                gemmini_extended_mvin(L->src, L->sp, L->cols, L->rows);
            }
        }
        for (; ld_next < ld_total; ld_next++) {
            const mb_pc_ld_t *L = &mb_pc_lds[nb][ld_next];
            gemmini_extended_mvin(L->src, L->sp, L->cols, L->rows);
        }
        if (!direct) {
            /* drain from the loop unit's layout: block (i, j) at half + (i*nJ + j)*16 */
            const uint32_t hb = half * (ACC_ROWS / 2);
            for (int i = 0; i < Ib; i++) {
                int q = i * 16;
                const int qe = q + 16 < Iv ? q + 16 : Iv;
                while (q < qe) {
                    const int r = q / Wv, ow = q % Wv;
                    int seg = Wv - ow; if (seg > qe - q) seg = qe - q;
                    int nv = OW - ow; if (nv > seg) nv = seg;
                    if (nv > 0) {
                        const int oh = oh0 + r;
                        for (int j = 0; j < nJ; j++) {
                            const int Jc = OC - 16 * j < 16 ? OC - 16 * j : 16;
                            const uint32_t a = MB_PC_ACC(hb + (i * nJ + j) * 16 + (q - i * 16));
                            for (int dy = 0; dy < up; dy++)
                                for (int dx = 0; dx < up; dx++)
                                    gemmini_extended_mvout(output + (((size_t)oh * up + dy) * x->out_pitch
                                                           + (size_t)ow * up + dx) * x->out_ps + 16 * j, a, Jc, nv);
                        }
                    }
                    q += seg;
                }
            }
            /* advance the loop unit's half: a 1-block loop that stores ONE element (1 row x
             * 1 col; a full block would be written at the output stride, past the buffer) to
             * a dummy buffer. (Interleaving this drain with the next tile's steps was tried and
             * measured slower on FireSim, r3e: the loop unit's two slots stall the CPU.) */
            MB_PC_LOOP(1, 1, 15, 15, 0, zblk, zblk + 16, NULL, mb_pc_dummy, DIM, 1, 1);
            half ^= 1;
        }
    }
#ifdef MB_LC_PROF
    _pw = mb_lc_rdcycle();
#endif
    mb_pc_restore_slots();
    gemmini_fence();
    if (direct && Wv > OW) {
        /* the virtual columns past OW landed on the output's zero ring: restore it */
        static int8_t zeros[256];
        for (int oh = 0; oh < OH; oh++)
            mb_lc_scatter2(output + ((size_t)oh * Wv + OW) * x->out_ps, (size_t)x->out_ps,
                           zeros, (size_t)OC, (size_t)(Wv - OW), 0);
        asm volatile("fence" ::: "memory");
    }
#ifdef MB_UNIT_USERMODE
    { extern int mb_pc_calls; mb_pc_calls++; }
#endif
#ifdef MB_LC_PROF
    printk("MB_LC_PROF C IC=%d IH=%d IW=%d OC=%d K=%d s2=%d up=%d R=%d tiles=%d direct=%d total=%lu fence_wait=%lu\n",
           IC, IH, IW, OC, KH, g.s2, up, R, nT, direct, mb_lc_rdcycle() - _p0, mb_lc_rdcycle() - _pw);
#endif
#undef MB_PC_LOOP
#undef MB_PC_MKLD
    return 1;
}


/* Gemmini-only target (no V): copy staged int8 output rows (pitch Wp pixels of OC bytes,
 * band rows b0 .. b0+nb) into the output buffer with pixel stride out_ps and a nearest
 * upsample by x->up, using the Gemmini DMA: each 16-pixel chunk is moved into the
 * scratchpad once (mvin, up to 64 channels per command) and written up*up times with
 * strided mvouts from the scratchpad (raw int8, no scaling). Chunks rotate over 32
 * scratchpad regions so the mvins of chunk n+1 overlap the mvouts of chunk n (Gemmini
 * orders accesses to the same scratchpad rows). */
#ifndef MB_GEM_UPCOPY
#define MB_GEM_UPCOPY 1
#endif
#if !MB_HAVE_V
static void mb_gem_upcopy(int8_t *output, const mb_lc_x_t *x, const int8_t *ntmp, int b0, int nb,
                          int Wp, int OW, int OC)
{
    const int up = x->up;
    const int nblk = (OC + DIM - 1) / DIM;            /* 16-channel blocks per pixel */
    const uint32_t region = (uint32_t)nblk * DIM;     /* scratchpad rows per chunk */
    gemmini_extended3_config_ld((size_t)OC, MVIN_SCALE_IDENTITY, false, 0);
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)NO_ACTIVATION << 2) | CONFIG_ST,
                             ((uint64_t)0x3F800000u << 32) | (uint32_t)((size_t)up * x->out_ps), k_CONFIG);
    uint32_t slot = 0;
    for (int oh = b0; oh < b0 + nb; oh++)
        for (int p0 = 0; p0 < OW; p0 += DIM, slot = (slot + 1) % 32) {
            const int n = OW - p0 < DIM ? OW - p0 : DIM;
            const uint32_t sp = slot * region;
            const int8_t *src = ntmp + ((size_t)(oh - b0) * Wp + p0) * OC;
            for (int c0 = 0; c0 < OC; c0 += 4 * DIM) {
                const int cols = OC - c0 < 4 * DIM ? OC - c0 : 4 * DIM;
                gemmini_extended_mvin(src + c0, sp + (uint32_t)(c0 / DIM) * DIM, cols, n);
            }
            for (int k = 0; k < nblk; k++) {
                const int cols = OC - k * DIM < DIM ? OC - k * DIM : DIM;
                for (int dy = 0; dy < up; dy++)
                    for (int dx = 0; dx < up; dx++)
                        gemmini_extended_mvout(output + ((((size_t)oh * up + dy) * x->out_pitch
                                               + (size_t)p0 * up + dx) * x->out_ps) + (size_t)k * DIM,
                                               sp + (uint32_t)k * DIM, cols, n);
            }
        }
    gemmini_fence();
}
#endif

/* racing-opt round 2: s2d == 2 convs read their 2x2 space-to-depth view straight from the
 * (unsliced, zero-ring) source rows, no staging copy. One s2d kernel row kh with source-row
 * parity dy reads 4C contiguous source bytes (s2d columns kw = 0,1 x parity dx = 0,1 x C)
 * per output pixel, consecutive output pixels 2C apart; the compiler (fuse_upcat
 * assign_geometry) stores the weights in the matching (kh, dy, kw, dx, c) K order. */
static void mb_mm_conv(const int8_t *input, const int8_t *weight, const int32_t *bias,
        int8_t *output, int IC, int IH, int IW, int OC, int KH, int KW, int PH, int PW,
        int output_offset, const int32_t *mult, const int32_t *shift, const uint16_t *sh16,
        int lo, int hi, const mb_lc_x_t *x)
{
    const int OH = IH + 2 * PH - KH + 1, OW = IW + 2 * PW - KW + 1;
    const int Hp = IH + 2 * PH;
#ifndef MB_PC_UP2_MAXOC
#if MB_HAVE_V
#define MB_PC_UP2_MAXOC 32
#else
/* Gemmini-only: loop_ws on an up-2 layer needs a CPU scatter of the staged
 * output (RVV on gemmini_rvv); path C2 drains it with 4 strided mvouts instead */
#define MB_PC_UP2_MAXOC 4096
#endif
#endif
#ifndef MB_PC_MODE
#define MB_PC_MODE 1   /* 0 off; 1 up=2 or OC <= 16 layers; 2 every eligible layer */
#endif
    if (x->native && MB_PC_MODE
            /* measured on FireSim (round 3, jobs r3d / r3dm2): path C2 wins on s2d layers,
             * OC <= 16 layers (A-DMA bound under loop_ws) and narrow 2x-upsample layers; loop_ws
             * stays better on wide upsample layers (d2 OC 48, e3.2 OC 96) and plain 3x3 layers */
            && (x->s2d ? IC >= 32 : ((MB_PC_MODE == 2 || OC <= 16 || (x->up == 2 && OC <= MB_PC_UP2_MAXOC)) && IC >= 8))
            && mb_pc_conv(input, weight, bias, output, IC, IH, IW, OC, KH, KW, PH, PW, x))
        return;
    /* in place: the input buffer already is the (padded) A matrix */
    const int inplace = !x->s2d && x->in_ps == IC
        && ((PH == 0 && PW == 0) || (x->in_halo && PW <= 1 && PH <= 1));
    /* virtual row pitch: the input buffer's pitch when read in place; for a staged
     * copy we choose it, and pick the output pitch when the native store can then
     * write straight into the output buffer */
    int Wp = inplace ? x->in_pitch : IW + 2 * PW;
    if (!inplace && x->native && x->up == 1 && x->out_pitch >= Wp) Wp = x->out_pitch;
    /* direct s2d read (native path): virtual pitch = the source pitch (one output row
     * advances two source rows = in_pitch steps of 2 pixels), about half the virtual
     * columns are discarded; output always via the staging scatter */
    const int8_t *ws2d = (x->s2d == 2) ? weight : NULL;
    if (ws2d) Wp = x->in_pitch;
#ifdef MB_LC_PROF
    unsigned long _m0 = mb_lc_rdcycle(), _mst = 0, _mw = 0, _mr = 0, _ma;
#endif
    /* 1. zero-padded compact NHWC copy (row copies; borders + one slack row zeroed) */
    const elem_t *A0;
    if (ws2d) {
        A0 = input - ((size_t)x->s2d_p * x->in_pitch + x->s2d_p) * x->in_ps;
    } else if (x->s2d) {
        /* stage the 2x2 space-to-depth view: Hp x Wp pixels of IC = 4*C bytes
         * (+ slack), (i, j, q*C + c) = X[2i + q/2 - p][2j + q%2 - p][c] */
        int8_t *P = mb_mm_pad;
        const int C = IC / 4;
        const size_t row = (size_t)Wp * IC;
        mb_mm_zero(P, (size_t)(Hp + 1) * row + (size_t)KW * IC);
        if (x->in_ps == C && (x->s2d_p % 2 == 0 || 1)) {
            /* pixels (2j+0-p, 2j+1-p) are 2C contiguous bytes in the source and land
             * contiguously at channels [dy*2C, dy*2C+2C) of s2d pixel (i, j) */
            for (int i = 0; i < Hp; i++)
                for (int dy = 0; dy < 2; dy++) {
                    const int r = 2 * i + dy - x->s2d_p;
                    if (r < 0 || r >= x->s2d_ih) continue;
                    /* full pairs: both columns 2j-p and 2j+1-p inside [0, iw) */
                    int j0 = (x->s2d_p + 1) / 2;               /* 2j - p >= 0 */
                    int j1 = (x->s2d_iw - 2 + x->s2d_p) / 2;    /* 2j + 1 - p <= iw - 1 */
                    if (j1 > Wp - 1) j1 = Wp - 1;
                    if (j1 >= j0)
                        mb_lc_scatter2(P + ((size_t)i * Wp + j0) * IC + (size_t)dy * 2 * C, (size_t)IC,
                                       input + ((size_t)r * x->in_pitch + (2 * j0 - x->s2d_p)) * C,
                                       (size_t)2 * C, (size_t)(j1 - j0 + 1), (size_t)2 * C);
                    /* edge columns (one of the pair outside): single C-byte copies */
                    for (int j = 0; j < Wp; j++) {
                        if (j >= j0 && j <= j1) continue;
                        for (int dx = 0; dx < 2; dx++) {
                            const int cc = 2 * j + dx - x->s2d_p;
                            if (cc < 0 || cc >= x->s2d_iw) continue;
                            mb_lc_scatter2(P + ((size_t)i * Wp + j) * IC + (size_t)(dy * 2 + dx) * C, 0,
                                           input + ((size_t)r * x->in_pitch + cc) * C, (size_t)C, 1, 0);
                        }
                    }
                }
        } else
        for (int i = 0; i < Hp; i++)
            for (int q = 0; q < 4; q++) {
                const int r = 2 * i + q / 2 - x->s2d_p;
                if (r < 0 || r >= x->s2d_ih) continue;
                const int dx = q % 2;
                int j0 = (x->s2d_p - dx + 1) / 2; if (j0 < 0) j0 = 0;
                int j1 = (x->s2d_iw - 1 + x->s2d_p - dx) / 2; if (j1 > Wp - 1) j1 = Wp - 1;
                if (j1 < j0) continue;
                mb_lc_scatter2(P + ((size_t)i * Wp + j0) * IC + (size_t)q * C, (size_t)IC,
                              input + ((size_t)r * x->in_pitch + (2 * j0 + dx - x->s2d_p)) * x->in_ps,
                              (size_t)C, (size_t)(j1 - j0 + 1), (size_t)2 * x->in_ps);
            }
        A0 = P;
    } else if (inplace) {
        /* zero ring present (or no padding): A starts at the padded origin */
        A0 = input - ((size_t)PH * x->in_pitch + PW) * IC;
    } else {
        int8_t *P = mb_mm_pad;
        const size_t row = (size_t)Wp * IC;
        mb_mm_zero(P, (size_t)PH * row);
        for (int h = 0; h < IH; h++) {
            int8_t *d = P + (size_t)(h + PH) * row;
            if (PW) mb_mm_zero(d, (size_t)PW * IC);
            if (x->in_ps == IC) mb_mm_copy(d + (size_t)PW * IC, input + (size_t)h * x->in_pitch * IC, (size_t)IW * IC);
            else for (int w = 0; w < IW; w++)
                mb_mm_copy(d + (size_t)(PW + w) * IC, input + ((size_t)h * x->in_pitch + w) * x->in_ps, (size_t)IC);
            if (Wp > PW + IW) mb_mm_zero(d + (size_t)(PW + IW) * IC, (size_t)(Wp - PW - IW) * IC);
        }
        mb_mm_zero(P + (size_t)(PH + IH) * row, (size_t)(Hp - PH - IH + 1) * row + (size_t)KW * IC);
        A0 = P;
    }
    asm volatile("fence" ::: "memory");
#ifdef MB_LC_PROF
    _mst = mb_lc_rdcycle() - _m0;
#endif

    const size_t I_all = (size_t)OH * Wp;
    /* K chunks: one per kernel row (A rows IC apart), or per (kernel row, source-row
     * parity) for the direct s2d read (A rows 2C apart, K = KW*2C each) */
    /* s2d: a chunk is `run` consecutive source pixels of one row parity: 4 (the
     * 2 s2d columns x 2 parities, contiguous when the source is unsliced) or 1 (a
     * channel slice of a wider buffer, e.g. a fused cat: one chunk per pixel) */
    const int run = 4;   /* (a per-pixel run of 1 for sliced sources measured slower than staging) */
    const int NKC = ws2d ? 2 * KH * (4 / run) : KH;
    const size_t K_kh = ws2d ? (size_t)run * (IC / 4) : (size_t)KW * IC;
    const size_t strA = ws2d ? (size_t)2 * x->in_ps : (size_t)IC;
    const size_t I_pad = (I_all + DIM - 1) / DIM * DIM, J_pad = ((size_t)OC + DIM - 1) / DIM * DIM;
    const size_t K_pad = (K_kh + DIM - 1) / DIM * DIM;
    /* tile factors: gemmini.h tiled_matmul_auto's double-buffered heuristic,
     * with the K of ONE kernel row as dim_K. */
    size_t tile_I = I_pad / DIM < db_max_tile_i_j ? I_pad / DIM : db_max_tile_i_j;
    size_t tile_J = J_pad / DIM < db_max_tile_i_j ? J_pad / DIM : db_max_tile_i_j;
    size_t tile_K = K_pad / DIM < db_max_tile_k ? K_pad / DIM : db_max_tile_k;
    const size_t max_spad_rows = BANK_NUM * BANK_ROWS / 2, max_acc_rows = ACC_ROWS / 2;
    for (;;) {
        bool inc = false;
        if (tiled_matmul_total_spad_rows(tile_I, tile_J + 1, tile_K) <= max_spad_rows &&
            tiled_matmul_total_acc_rows(tile_I, tile_J + 1) <= max_acc_rows &&
            (tile_J + 1) * DIM <= J_pad) { tile_J++; inc = true; }
        if (tiled_matmul_total_spad_rows(tile_I + 1, tile_J, tile_K) <= max_spad_rows &&
            tiled_matmul_total_acc_rows(tile_I + 1, tile_J) <= max_acc_rows &&
            (tile_I + 1) * DIM <= I_pad) { tile_I++; inc = true; }
        if (tiled_matmul_total_spad_rows(tile_I, tile_J, tile_K + 1) <= max_spad_rows &&
            (tile_K + 1) * DIM <= K_pad) { tile_K++; inc = true; }
        if (!inc) break;
    }
    /* the drain of one row tile must fit a drain buffer */
    while (tile_I > 1 && tile_I * DIM * (size_t)OC > MB_MM_DRAIN_ELEMS) tile_I--;
    /* at least MB_MM_MIN_TILES row tiles when the layer is big enough, so the RVV
     * requant of tile i overlaps Gemmini on tile i+1 (a single tile cannot
     * overlap at all); costs a re-load of the weights per extra tile. */
#ifndef MB_MM_MIN_TILES
#define MB_MM_MIN_TILES 4
#endif
    if (!x->native) {
        const size_t rows16 = I_pad / DIM;
        size_t cap = (rows16 + MB_MM_MIN_TILES - 1) / MB_MM_MIN_TILES;
        if (cap < 1) cap = 1;
        if (tile_I > cap) tile_I = cap;
    }
    const size_t I0 = (I_pad / DIM + tile_I - 1) / tile_I;
    const size_t J0 = (J_pad / DIM + tile_J - 1) / tile_J;
    const size_t K0 = (K_pad / DIM + tile_K - 1) / tile_K;
    const bool no_bias = bias == NULL;
    const void *Dbase = no_bias ? (const void *)1 : (const void *)bias;

    if (x->native) {
        /* ---- Gemmini native scaling: the hardware loop stores int8 directly ----
         * C = round_half_even(acc * gscale) (fp32, in the accumulator read-out),
         * saturated to int8, ReLU if grelu. Virtual row q of the output goes to
         * dst + q*ops: straight into the output buffer when its pitch equals the
         * virtual pitch Wp (the zero-ring layouts are chosen so), else into a
         * staging buffer that is then copied (and nearest-upsampled) by RVV. */
#ifndef MB_LC_NTMP_BYTES
#define MB_LC_NTMP_BYTES (128 * 1024)
#endif
        static int8_t ntmp[MB_LC_NTMP_BYTES] __attribute__((aligned(64)));
        const int direct = (x->up == 1 && x->out_pitch == Wp);
        /* staged outputs go through ntmp in bands of whole output rows (one band for
         * these nets; larger inputs, e.g. a 240x180 detector, take several) */
        const int RB = direct ? OH : (int)(sizeof(ntmp) / ((size_t)Wp * OC));
        if (RB < 1) return;   /* one virtual row > 128 KB: not supported */
        int8_t *dstC = direct ? output : ntmp;
        const size_t ops_c = direct ? (size_t)x->out_ps : (size_t)OC;
        const int act = x->grelu ? RELU : NO_ACTIVATION;
        const bool no_bias = bias == NULL;
        const void *Dbase = no_bias ? (const void *)1 : (const void *)bias;
        gemmini_extended_config_ex(WEIGHT_STATIONARY, act & 3, 0, 1, false, false);
        /* config_st with the fp32 scale BITS: the vendored gemmini_params.h this
         * target builds against declares acc_scale_t = int32 (Q31 layout), so the
         * stock macro would cast the float to an integer; the fixed3 bitstream's
         * DefaultGemminiConfig scale unit takes an IEEE fp32 in rs2[63:32]. */
        {
            union { float f; uint32_t u; } gsb = { x->gscale };
            ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)(act & 3) << 2) | CONFIG_ST,
                                     ((uint64_t)gsb.u << 32) | (uint32_t)(ops_c * sizeof(elem_t)), k_CONFIG);
        }
        gemmini_extended3_config_ld(strA * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
        gemmini_extended3_config_ld((size_t)OC * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
        gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);
        const elem_t *Wb = ws2d ? ws2d : weight;
        for (int b0 = 0; b0 < OH; b0 += RB) {
          const int nb = OH - b0 < RB ? OH - b0 : RB;
          const elem_t *A0b = A0 + (size_t)b0 * Wp * strA;
          const size_t I_all = (size_t)nb * Wp;
          const size_t I_pad = (I_all + DIM - 1) / DIM * DIM;
          const size_t I0 = (I_pad / DIM + tile_I - 1) / tile_I;
            for (size_t i0 = 0; i0 < I0; i0++) {
                const size_t _I = i0 < I0 - 1 ? tile_I : (I_pad / DIM) - i0 * tile_I;
                const size_t row0 = i0 * tile_I * DIM;
                const size_t pad_I = (row0 + _I * DIM > I_all) ? row0 + _I * DIM - I_all : 0;
                for (size_t j0 = 0; j0 < J0; j0++) {
                    const size_t _J = j0 < J0 - 1 ? tile_J : (J_pad / DIM) - j0 * tile_J;
                    const size_t pad_J = (j0 == J0 - 1) ? J_pad - OC : 0;
                    for (int kh = 0; kh < NKC; kh++)
                        for (size_t k0 = 0; k0 < K0; k0++) {
                            const size_t _K = k0 < K0 - 1 ? tile_K : (K_pad / DIM) - k0 * tile_K;
                            const size_t pad_K = (k0 == K0 - 1) ? K_pad - K_kh : 0;
                            /* chunk kh: kernel row kh, or (s2d) source row 2*(kh/2) + kh%2 */
                            const size_t aoff = ws2d
                                ? ((size_t)(kh / (4 / run)) * x->in_pitch + (size_t)(kh % (4 / run)) * run) * x->in_ps
                                : (size_t)kh * Wp * IC;
                            const elem_t *a = A0b + aoff + row0 * strA + k0 * tile_K * DIM;
                            const elem_t *b = Wb + ((size_t)kh * K_kh + k0 * tile_K * DIM) * OC + j0 * tile_J * DIM;
                            const void *pre = (kh == 0 && k0 == 0)
                                ? (const void *)((const int8_t *)Dbase + j0 * tile_J * DIM * sizeof(acc_t)) : NULL;
                            void *out = (kh == NKC - 1 && k0 == K0 - 1)
                                ? (void *)(dstC + row0 * ops_c + j0 * tile_J * DIM) : NULL;
                            sp_tiled_matmul_ws(a, b, pre, out,
                                MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, (scale_acc_t)1,
                                _I, _J, _K, pad_I, pad_J, pad_K,
                                strA, (size_t)OC, (size_t)OC, ops_c,
                                false, false, false, false, no_bias, true, act, 0, 0);
                        }
                }
            }
    #ifdef MB_LC_PROF
            _ma = mb_lc_rdcycle();
    #endif
            gemmini_fence();
    #ifdef MB_LC_PROF
            _mw += mb_lc_rdcycle() - _ma;
            _ma = mb_lc_rdcycle();
    #endif
    #ifdef MB_UNIT_DEBUG
            printf("native dbg: direct=%d Wp=%d I0=%d J0=%d K0=%d tile %d %d %d gscale=%g first=%d %d %d\n", direct, Wp,
                   (int)I0, (int)J0, (int)K0, (int)tile_I, (int)tile_J, (int)tile_K, x->gscale, dstC[0], dstC[1], dstC[2]);
    #endif
            if (direct) {
                /* the Wp - OW virtual columns per row landed on the output's zero ring
                 * (right edge of row oh, left edge of row oh+1): restore the zeros */
                if (Wp > OW) {
                    static int8_t zeros[256];
                    for (int oh = 0; oh < OH; oh++)
                        mb_lc_scatter2(output + ((size_t)oh * Wp + OW) * x->out_ps, (size_t)x->out_ps,
                                       zeros, (size_t)OC, (size_t)(Wp - OW), 0);
                }
#if !MB_HAVE_V
            } else if (MB_GEM_UPCOPY) {
                /* Gemmini-only: the staged rows are copied (and nearest-upsampled) by the
                 * Gemmini DMA, not by the CPU */
                mb_gem_upcopy(output, x, ntmp, b0, nb, Wp, OW, OC);
#endif
            } else {
                const int up = x->up;
                for (int oh = b0; oh < b0 + nb; oh++)
                    for (int dy = 0; dy < up; dy++)
                        for (int dx = 0; dx < up; dx++)
                            mb_lc_scatter2(output + (((size_t)oh * up + dy) * x->out_pitch + dx) * x->out_ps,
                                           (size_t)up * x->out_ps, ntmp + (size_t)(oh - b0) * Wp * OC,
                                           (size_t)OC, (size_t)OW, (size_t)OC);
            }
            asm volatile("fence" ::: "memory");
        }
#ifdef MB_LC_PROF
        _mr += mb_lc_rdcycle() - _ma;
        printk("MB_LC_PROF N IC=%d IH=%d IW=%d OC=%d K=%d s2d=%d direct=%d tiles(I=%d J=%d K=%d) I0=%d total=%lu stage=%lu gemmini=%lu fixup=%lu\n",
               IC, IH, IW, OC, KH, x->s2d, direct, (int)tile_I, (int)tile_J, (int)tile_K, (int)I0,
               mb_lc_rdcycle() - _m0, _mst, _mw, _mr);
#endif
        return;
    }
    gemmini_extended_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0, 1, false, false);
    gemmini_extended_config_st((size_t)OC * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
    gemmini_extended3_config_ld((size_t)IC * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
    gemmini_extended3_config_ld((size_t)OC * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);   /* repeating bias */

    static int32_t rep_m[MB_LC_REP], rep_s[MB_LC_REP];
    static uint16_t rep_s16[MB_LC_REP];
    int rep_key = -1;

#define MB_MM_ISSUE(I0IDX, DRAIN, NL, AFTER) do {                                \
        int _l = 0;                                                  \
        const size_t _i0 = (I0IDX);                                                     \
        const size_t _I = _i0 < I0 - 1 ? tile_I : (I_pad / DIM) - _i0 * tile_I;         \
        const size_t _rows = _I * DIM;                                                  \
        const size_t _row0 = _i0 * tile_I * DIM;                                        \
        const size_t _pad_I = (_row0 + _rows > I_all) ? _row0 + _rows - I_all : 0;      \
        for (size_t j0 = 0; j0 < J0; j0++) {                                            \
            const size_t _J = j0 < J0 - 1 ? tile_J : (J_pad / DIM) - j0 * tile_J;       \
            const size_t _pad_J = (j0 == J0 - 1) ? J_pad - OC : 0;                      \
            for (int kh = 0; kh < KH; kh++)                                             \
              for (size_t k0 = 0; k0 < K0; k0++) {                                      \
                const size_t _K = k0 < K0 - 1 ? tile_K : (K_pad / DIM) - k0 * tile_K;   \
                const size_t _pad_K = (k0 == K0 - 1) ? K_pad - K_kh : 0;                \
                const elem_t *a = A0 + (_row0 + (size_t)kh * Wp) * IC + k0 * tile_K * DIM; \
                const elem_t *b = weight + ((size_t)kh * K_kh + k0 * tile_K * DIM) * OC  \
                                  + j0 * tile_J * DIM;                                  \
                const void *pre = (kh == 0 && k0 == 0)                                  \
                    ? (const void *)((const int8_t *)Dbase + j0 * tile_J * DIM * sizeof(acc_t)) : NULL; \
                void *out = (kh == KH - 1 && k0 == K0 - 1)                              \
                    ? (void *)((DRAIN) + j0 * tile_J * DIM) : NULL;                     \
                sp_tiled_matmul_ws(a, b, pre, out,                                      \
                    MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, (scale_acc_t)1,           \
                    _I, _J, _K, _pad_I, _pad_J, _pad_K,                                 \
                    (size_t)IC, (size_t)OC, (size_t)OC, (size_t)OC,                     \
                    false, false, true, false, no_bias, true, NO_ACTIVATION, 0, 0);     \
                AFTER; _l++;                                                            \
              }                                                                         \
        }                                                                               \
    } while (0)

    /* Pipeline: the loop_ws commands of row tile i0+1 are issued one at a time,
     * and between them RVV requantizes a slice of row tile i0 (a loop_ws
     * command blocks the CPU while Gemmini's two loop slots are busy, so
     * interleaving is what lets the requant overlap the compute). */
    const int nloops = (int)(J0 * KH * K0);
#ifdef MB_LC_PROF
#define MB_MM_PT0 unsigned long _r0 = mb_lc_rdcycle()
#define MB_MM_PT1 _mr += mb_lc_rdcycle() - _r0
#else
#define MB_MM_PT0 (void)0
#define MB_MM_PT1 (void)0
#endif
#ifdef MB_RQ_HELPER
    const int helper_on = mb_rq_start();
    int helper_busy = 0;
#endif
    MB_MM_ISSUE(0, mb_mm_drain[0], nloops, (void)0);
    for (size_t i0 = 0; i0 < I0; i0++) {
#ifdef MB_LC_PROF
        _ma = mb_lc_rdcycle();
#endif
        gemmini_fence();
#ifdef MB_RQ_HELPER
        /* the helper's previous job read drain[(i0+1)&1]: it must be done before
         * the next row tile's mvouts overwrite that buffer */
        if (helper_busy) { mb_rq_wait(); helper_busy = 0; }
#endif
#ifdef MB_LC_PROF
        _mw += mb_lc_rdcycle() - _ma;
#endif
        const size_t row0 = i0 * tile_I * DIM;
        size_t rows = tile_I * DIM;
        if (row0 + rows > I_all) rows = I_all - row0;
        size_t mine = rows;
#ifdef MB_RQ_HELPER
        if (helper_on && rows >= 32) {
            mine = rows / 2;
            mb_rq_job_t job = { mb_mm_drain[i0 & 1] + mine * OC, (int)(row0 + mine), (int)(rows - mine),
                                Wp, OW, OC, output, mult, shift, sh16, output_offset, lo, hi, *x };
            mb_rq_post(&job);
            helper_busy = 1;
        }
#endif
        int done = 0;
#define MB_MM_SLICE(L) do {                                                       \
            int _upto = (int)((mine * (size_t)((L) + 1)) / (size_t)nloops);      \
            if (_upto > done) {                                                  \
                MB_MM_PT0;                                                       \
                mb_mm_requant(mb_mm_drain[i0 & 1] + (size_t)done * OC, (int)row0 + done, \
                    _upto - done, Wp, OW, OC, output, mult, shift, sh16,         \
                    rep_m, rep_s, rep_s16, &rep_key, output_offset, lo, hi, x);  \
                done = _upto;                                                    \
                MB_MM_PT1;                                                       \
            }                                                                    \
        } while (0)
        if (i0 + 1 < I0) MB_MM_ISSUE(i0 + 1, mb_mm_drain[(i0 + 1) & 1], nloops, MB_MM_SLICE(_l));
        if (done < (int)mine) {
            MB_MM_PT0;
            mb_mm_requant(mb_mm_drain[i0 & 1] + (size_t)done * OC, (int)row0 + done,
                          (int)mine - done, Wp, OW, OC, output, mult, shift, sh16,
                          rep_m, rep_s, rep_s16, &rep_key, output_offset, lo, hi, x);
            MB_MM_PT1;
        }
#undef MB_MM_SLICE
    }
    gemmini_fence();
#ifdef MB_RQ_HELPER
    if (helper_busy) mb_rq_wait();
#endif
#ifdef MB_LC_PROF
    printk("MB_LC_PROF B IC=%d IH=%d IW=%d OC=%d K=%d s2d=%d tiles(I=%d J=%d K=%d) I0=%d loops/tile=%d total=%lu stage=%lu fence_wait=%lu requant=%lu\n",
           IC, IH, IW, OC, KH, x->s2d, (int)tile_I, (int)tile_J, (int)tile_K, (int)I0, nloops,
           mb_lc_rdcycle() - _m0, _mst, _mw, _mr);
#endif
#undef MB_MM_PT0
#undef MB_MM_PT1
#undef MB_MM_ISSUE
}

#if defined(MB_LC_MICRO) && MB_HAVE_V
/* racing-opt store-pattern microbenchmark (profiling builds only): scatter n
 * pixels of P=12 bytes to pixel stride 36 (e0.0's cat slice) four ways. */
static int8_t mb_mc_src[5120 * 12] __attribute__((aligned(64)));
static int8_t mb_mc_dst[5120 * 36] __attribute__((aligned(64)));
static void mb_lc_micro(void)
{
    const size_t n = 5120, P = 12, ds = 36;
    unsigned long t0, t1, t2, t3, t4, t5;
    for (size_t i = 0; i < n * P; i++) mb_mc_src[i] = (int8_t)i;
    t0 = mb_lc_rdcycle();
    { const size_t vl = __riscv_vsetvl_e8m1(P);      /* A: per-pixel unit-stride copies (4 in flight) */
      for (size_t p = 0; p + 4 <= n; p += 4) {
        vint8m1_t a = __riscv_vle8_v_i8m1(mb_mc_src + (p+0)*P, vl), b = __riscv_vle8_v_i8m1(mb_mc_src + (p+1)*P, vl);
        vint8m1_t c = __riscv_vle8_v_i8m1(mb_mc_src + (p+2)*P, vl), d = __riscv_vle8_v_i8m1(mb_mc_src + (p+3)*P, vl);
        __riscv_vse8_v_i8m1(mb_mc_dst + (p+0)*ds, a, vl); __riscv_vse8_v_i8m1(mb_mc_dst + (p+1)*ds, b, vl);
        __riscv_vse8_v_i8m1(mb_mc_dst + (p+2)*ds, c, vl); __riscv_vse8_v_i8m1(mb_mc_dst + (p+3)*ds, d, vl); } }
    t1 = mb_lc_rdcycle();
    for (size_t j = 0; j < P / 4; j++)               /* B: strided e32 load/store */
      for (size_t p = 0; p < n; ) { size_t vl = __riscv_vsetvl_e32m8(n - p);
        vuint32m8_t v = __riscv_vlse32_v_u32m8((const void *)(mb_mc_src + p*P + 4*j), (ptrdiff_t)P, vl);
        __riscv_vsse32_v_u32m8((void *)(mb_mc_dst + p*ds + 4*j), (ptrdiff_t)ds, v, vl); p += vl; }
    t2 = mb_lc_rdcycle();
    for (size_t p = 0; p < n; ) {                     /* C: unit-stride seg load, strided seg store */
        size_t vl = __riscv_vsetvl_e32m2(n - p);
        vuint32m2x3_t v = __riscv_vlseg3e32_v_u32m2x3((const void *)(mb_mc_src + p*P), vl);
        __riscv_vssseg3e32_v_u32m2x3((void *)(mb_mc_dst + p*ds), (ptrdiff_t)ds, v, vl); p += vl; }
    t3 = mb_lc_rdcycle();
    for (size_t p = 0; p < n; p++) {                  /* D: scalar 8 + 4 byte moves */
        uint64_t a; uint32_t b; __builtin_memcpy(&a, mb_mc_src + p*P, 8); __builtin_memcpy(&b, mb_mc_src + p*P + 8, 4);
        __builtin_memcpy(mb_mc_dst + p*ds, &a, 8); __builtin_memcpy(mb_mc_dst + p*ds + 8, &b, 4); }
    t4 = mb_lc_rdcycle();
    { const size_t vl = __riscv_vsetvl_e8m1(P);      /* E: per-pixel, dependent load->store */
      for (size_t p = 0; p < n; p++) __riscv_vse8_v_i8m1(mb_mc_dst + p*ds, __riscv_vle8_v_i8m1(mb_mc_src + p*P, vl), vl); }
    t5 = mb_lc_rdcycle();
    printk("MB_LC_MICRO n=%d P=12 ds=36: A_unit4=%lu B_strided32=%lu C_seg3_strided=%lu D_scalar=%lu E_unit1=%lu\n",
           (int)n, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4);
}
#endif

static void mb_lc_conv(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max, const mb_lc_x_t *x)
{
#if MB_HAVE_V
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");   /* RNU */
#endif
#if defined(MB_LC_MICRO) && MB_HAVE_V
    { static int once; if (!once) { once = 1; mb_lc_micro(); } }
#endif
    const int OH = (IH + 2*PH - KH) / SH + 1;
    const int OW = (IW + 2*PW - KW) / SW + 1;
    int ok = (KH == KW) && (SH == SW) && (PH == PW) && PH < KH
             && input_offset == 0 && filter_offset == 0 && N == 1
             && OC <= 65535 && IC <= 65535 && x->in_ps <= 65535
             && (x->up == 1 || x->up == 2) && x->sh2 >= 0 && x->sh2 <= 31 && OC <= 4096;
    for (int oc = 0; ok && oc < OC; oc++)
        if (output_shift[oc] < 0 || output_shift[oc] > 31) ok = 0;
#ifndef MB_LC_NO_MM
    if (x->s2d && (IC % 4 || !mb_mm_ok(IC, IH, IW, OC, KH, KW, SH, SW, PH, PW))) ok = 0;
#else
    if (x->s2d) ok = 0;
#endif
    if (!ok) {
        mb_lc_conv_scalar_nhwc(input, weight, bias, output, N, IC, IH, IW, OC,
            KH, KW, SH, SW, PH, PW, input_offset, filter_offset, output_offset,
            output_multiplier, output_shift, activation_min, activation_max, x);
        return;
    }

#ifndef MB_LC_NO_MM
    /* path B first: the loop_conv tile heuristic below (iterative shrink/grow over
     * tiled_conv_total_spad_rows) cost 20-90k cycles per layer and path B ignores it */
    if (mb_mm_ok(IC, IH, IW, OC, KH, KW, SH, SW, PH, PW)) {
        static uint16_t sh16b[4096];
        if (!x->native)
            for (int oc = 0; oc < OC && oc < 4096; oc++) sh16b[oc] = (uint16_t)output_shift[oc];
#ifndef MB_UNIT_USERMODE
        asm volatile("csrs mstatus, %0" : : "r"(0x18000) : "memory");
#endif
        gemmini_flush(0);
        gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, 0, 1, SH, false, false, false);
        mb_mm_conv(input, weight, bias, output, IC, IH, IW, OC, KH, KW, PH, PW,
                   output_offset, output_multiplier, output_shift, sh16b,
                   activation_min, activation_max, x);
        return;
    }
#endif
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
    static uint16_t rep_s16[MB_LC_REP], sh16[4096];
    for (int oc = 0; oc < OC && oc < 4096; oc++) sh16[oc] = (uint16_t)output_shift[oc];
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
#define MB_LC_ISSUE_LOOPS(T, HALF) do {                                              \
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
                (HALF) = mb_lc_c_row;                                           \
                mb_lc_c_row = (mb_lc_c_row + ACC_ROWS / 2) % ACC_ROWS;          \
              }                                                                 \
            }                                                                   \
          }                                                                     \
        }                                                                       \
    } while (0)
#define MB_LC_ISSUE_MVOUT(T, DRAIN, HALF) do {                                  \
        const int porows_ = (T).porows_, pocols_ = (T).pocols_, pochs_ = (T).pochs_; \
        gemmini_extended_config_st((size_t)pochs_ * sizeof(acc_t),              \
                                   NO_ACTIVATION, ACC_SCALE_IDENTITY);          \
        const int area = porows_ * pocols_;                                     \
        for (int och = 0; och < pochs_; och += DIM) {                           \
          const int J = pochs_ - och > DIM ? DIM : pochs_ - och;                \
          for (int orr = 0; orr < porows_; orr++)                               \
            for (int occ = 0; occ < pocols_; occ += DIM) {                      \
              const int I = pocols_ - occ > DIM ? DIM : pocols_ - occ;          \
              const uint32_t row = (HALF) + (uint32_t)((och / DIM) * area       \
                                 + orr * pocols_ + occ);                        \
              const uint32_t la = (1u << 31) | (1u << 29) | row;                \
              gemmini_extended_mvout((DRAIN) + ((size_t)orr * pocols_ + occ) * pochs_ + och, \
                                     la, J, I);                                 \
            }                                                                   \
        }                                                                       \
    } while (0)

#ifdef MB_LC_PROF
    unsigned long _t0 = mb_lc_rdcycle(), _tw = 0, _ti = 0, _tr = 0, _a, _b;
#define MB_LC_T(V, STMT) do { _a = mb_lc_rdcycle(); STMT; _b = mb_lc_rdcycle(); V += _b - _a; } while (0)
#else
#define MB_LC_T(V, STMT) do { STMT; } while (0)
#endif
    /* Pipeline: Gemmini runs group g+1's loop while RVV requantizes group g.
     * The raw mvouts of a group must follow its loop in the command stream and
     * block the CPU until that loop has been unrolled, so they are issued
     * AFTER the overlapped requant. */
    uint32_t halves[2] = {0, 0};
    MB_LC_TILE_OF(0, tiles[0]);
    MB_LC_T(_ti, MB_LC_ISSUE_LOOPS(tiles[0], halves[0]));
    MB_LC_T(_ti, MB_LC_ISSUE_MVOUT(tiles[0], mb_lc_drain[0], halves[0]));
    for (int g = 0; g < ngroups; g++) {
        MB_LC_T(_tw, gemmini_fence());
        const int nx = (g + 1) & 1;
        if (g + 1 < ngroups) {
            MB_LC_TILE_OF(g + 1, tiles[nx]);
            MB_LC_T(_ti, MB_LC_ISSUE_LOOPS(tiles[nx], halves[nx]));
        }
        MB_LC_T(_tr, mb_lc_requant_tile(mb_lc_drain[g & 1], &tiles[g & 1], output, OW, OC,
            output_multiplier, output_shift, rep_m, rep_s, rep_s16, sh16, &rep_key,
            output_offset, activation_min, activation_max, x));
        if (g + 1 < ngroups)
            MB_LC_T(_ti, MB_LC_ISSUE_MVOUT(tiles[nx], mb_lc_drain[nx], halves[nx]));
    }
    MB_LC_T(_tw, gemmini_fence());
#ifdef MB_LC_PROF
    printk("MB_LC_PROF IC=%d IH=%d IW=%d OC=%d K=%d S=%d tile(r=%d c=%d oc=%d kr=%d kc=%d kch=%d) groups=%d total=%lu issue=%lu fence_wait=%lu requant=%lu\n",
           IC, IH, IW, OC, KH, SH, porows, pocols, pochs, krows, kcols, kchs, ngroups,
           mb_lc_rdcycle() - _t0, _ti, _tw, _tr);
#endif
#undef MB_LC_T
#undef MB_LC_TILE_OF
#undef MB_LC_ISSUE_LOOPS
#undef MB_LC_ISSUE_MVOUT
}

#endif /* MB_LOOPCONV_IMPL_H */
