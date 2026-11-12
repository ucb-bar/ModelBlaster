/* source: curated */
/* algorithm: rvv_pc_i16w */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). PER-CHANNEL port of the production tiled-direct
 * conv (kernels/rvv/rvv_conv2d_s8_rvv_vsmul_vnclip.c, path A: OC-vectorised,
 * output-pixel register tiling 4 -> 2 -> 1, size_t-hoisted indexing, OC slab
 * blocking), with two Saturn-directed changes:
 *
 *  1. Per-channel requantize fully in vector registers: vsmul.vv (RNU) against
 *     the per-OC multiplier vector, vssra.vv (RNU) against the per-OC shift
 *     vector, + offset, vmax/vmin clamp, two vncvt narrows. Exactly the
 *     reference's (acc*M + 2^30) >> 31 then (x + 2^(s-1)) >> s. No mask-producing
 *     compares at SEW>=32 (Saturn byte-split VRF bug) and no .vi shifts at e64.
 *     The old per-channel kernel (`direct`) drained lanes to memory and
 *     requantised in scalar code: that is the 2.1x it lost to per-tensor.
 *  2. Weights pre-widened to int16 once per call (scratch), so the inner loop is
 *     ONE vector instruction per (tap, pixel) -- vwmacc.vx e16->e32 -- instead of
 *     vwadd + vwmacc. On Saturn D128 the int32-result multiply-accumulate retires
 *     DLEN/32 = 4 lanes per cycle, so this loop's ceiling is 4 MAC/cycle; the
 *     vwadd it removes cost another 8 lanes-per-cycle slot per weight vector.
 *
 * Weights IHWOC ([IC][KH][KW][OC], weight_layout="ihwoc", packed at codegen).
 * NCHW activations. Symmetric quant (input/filter offset must be 0, as in every
 * ModelBlaster int8 extract); a shift outside [0,31] or nonzero offsets take the
 * scalar path (same arithmetic). */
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
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif

#ifndef MB_PCI16_WMAX
#define MB_PCI16_WMAX (512 * 1024)   /* int16 elements (1 MiB) */
#endif
static int16_t mb_pci16_w[MB_PCI16_WMAX] __attribute__((aligned(64)));

static inline vint8m1_t mb_pci16_rq(vint32m4_t a, const int32_t *m, const int32_t *s,
                                    int off, int lo, int hi, size_t vl)
{
    vint32m4_t vm = __riscv_vle32_v_i32m4(m, vl);
    vuint32m4_t vs = __riscv_vle32_v_u32m4((const uint32_t *)s, vl);
    a = __riscv_vsmul_vv_i32m4(a, vm, __RISCV_VXRM_RNU, vl);
    a = __riscv_vssra_vv_i32m4(a, vs, __RISCV_VXRM_RNU, vl);
    a = __riscv_vadd_vx_i32m4(a, off, vl);
    a = __riscv_vmax_vx_i32m4(a, lo, vl);
    a = __riscv_vmin_vx_i32m4(a, hi, vl);
    return __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(a, vl), vl);
}

static void mb_pci16_scalar(const int8_t *input, const int8_t *weight,
        const int32_t *bias, int8_t *output, int N, int IC, int IH, int IW, int OC,
        int KH, int KW, int SH, int SW, int PH, int PW, int ioff, int foff, int ooff,
        const int32_t *mult, const int32_t *shift, int lo, int hi)
{
    const int OH = (IH + 2*PH - KH) / SH + 1, OW = (IW + 2*PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
      for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++)
          for (int ow = 0; ow < OW; ow++) {
            int32_t acc = bias ? bias[oc] : 0;
            for (int ic = 0; ic < IC; ic++)
              for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                  const int ih = oh*SH - PH + kh, iw = ow*SW - PW + kw;
                  int32_t v = ioff;
                  if (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
                    v += input[(((size_t)n*IC + ic)*IH + ih)*IW + iw];
                  acc += v * ((int32_t)weight[(((size_t)ic*KH + kh)*KW + kw)*OC + oc] + foff);
                }
            int64_t p = (int64_t)acc * mult[oc];
            p = (p + ((int64_t)1 << 30)) >> 31;
            int32_t s = (int32_t)p; const int sh = shift[oc];
            if (sh > 0) s = (int32_t)(((int64_t)s + ((int64_t)1 << (sh - 1))) >> sh);
            else if (sh < 0) s <<= -sh;
            s += ooff; if (s < lo) s = lo; if (s > hi) s = hi;
            output[(((size_t)n*OC + oc)*OH + oh)*OW + ow] = (int8_t)s;
          }
}

/* Tiles of 4 and 1 output pixels, OC lanes [oc_base, oc_base+vl). Sizeless RVV
 * types cannot live in arrays, hence the explicit accumulators. */
#define MB_PCI16_X(T) ((interior) ? q[(T) * SW] : \
    ((iw0 + kw + (T) * SW >= 0 && iw0 + kw + (T) * SW < IW) ? in_row[iw0 + kw + (T) * SW] : 0))
#define MB_PCI16_LOOP(BODY) \
    for (int ic = 0; ic < IC; ic++) {                                             \
        const int8_t *in_ic = input + ((size_t)n * IC + ic) * IH * IW;            \
        const int16_t *w_ic = mb_pci16_w + (size_t)ic * KH * KW * OC + oc_base;   \
        for (int kh = 0; kh < KH; kh++) {                                         \
            const int ih = oh * SH - PH + kh;                                     \
            if (ih < 0 || ih >= IH) continue;  /* zero pad, offset 0 */           \
            const int8_t *in_row = in_ic + (size_t)ih * IW;                       \
            const int16_t *wq = w_ic + (size_t)kh * KW * OC;                      \
            const int iw0 = ow * SW - PW;                                         \
            for (int kw = 0; kw < KW; kw++, wq += OC) {                           \
                vint16m2_t w16 = __riscv_vle16_v_i16m2(wq, vl);                   \
                const int8_t *q = in_row + iw0 + kw;                              \
                BODY                                                              \
            }                                                                     \
        }                                                                         \
    }
#define MB_PCI16_ST(A, T) __riscv_vsse8_v_i8m1(op + (T), (ptrdiff_t)OH * OW,       \
    mb_pci16_rq((A), output_multiplier + oc_base, output_shift + oc_base,          \
                output_offset, activation_min, activation_max, vl), vl)

void kernel_conv2d_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");   /* RNU */
    const size_t R = (size_t)IC * KH * KW;
    int ok = input_offset == 0 && filter_offset == 0 && R * (size_t)OC <= MB_PCI16_WMAX;
    for (int oc = 0; ok && oc < OC; oc++)
        if (output_shift[oc] < 0 || output_shift[oc] > 31) ok = 0;
    if (!ok) {
        mb_pci16_scalar(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW,
                        PH, PW, input_offset, filter_offset, output_offset,
                        output_multiplier, output_shift, activation_min, activation_max);
        return;
    }
    /* widen weights once (IHWOC order kept). Hand-written so every vector
     * memory op runs under a vtype whose SEW equals its EEW: compilers fold
     * this into "vle8 under e16" (GCC 14) or an illegal "vsext.vf2 under e8"
     * (GCC 13), and mixed-EEW unit-stride accesses are treated as a hazard on
     * this Saturn build (see rvv_conv2d_s8_rvv_vsmul_vnclip.c's noipa note). */
    {
        const int8_t *src = weight; int16_t *dst = mb_pci16_w;
        size_t n = R * OC;
        while (n) {
            size_t vl;
            __asm__ volatile(
                "vsetvli %0, %3, e8, m4, ta, ma\n\t"
                "vle8.v v8, (%1)\n\t"
                "vwadd.vx v16, v8, zero\n\t"
                "vsetvli zero, %0, e16, m8, ta, ma\n\t"
                "vse16.v v16, (%2)\n\t"
                : "=&r"(vl) : "r"(src), "r"(dst), "r"(n)
                : "memory", "v8", "v9", "v10", "v11", "v16", "v17", "v18", "v19",
                  "v20", "v21", "v22", "v23");
            src += vl; dst += vl; n -= vl;
        }
    }
    const int OH = (IH + 2*PH - KH) / SH + 1, OW = (IW + 2*PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
      for (int oh = 0; oh < OH; oh++) {
        int ow = 0;
        for (; ow + 4 <= OW; ow += 4) {
          const int iw0 = ow * SW - PW;
          const int interior = iw0 >= 0 && iw0 + 3 * SW + KW - 1 < IW;
          for (int oc_base = 0; oc_base < OC; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc_base));
            vint32m4_t a0 = bias ? __riscv_vle32_v_i32m4(bias + oc_base, vl)
                                 : __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t a1 = a0, a2 = a0, a3 = a0;
            MB_PCI16_LOOP(
                a0 = __riscv_vwmacc_vx_i32m4(a0, MB_PCI16_X(0), w16, vl);
                a1 = __riscv_vwmacc_vx_i32m4(a1, MB_PCI16_X(1), w16, vl);
                a2 = __riscv_vwmacc_vx_i32m4(a2, MB_PCI16_X(2), w16, vl);
                a3 = __riscv_vwmacc_vx_i32m4(a3, MB_PCI16_X(3), w16, vl);)
            int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW + (size_t)oh * OW + ow;
            MB_PCI16_ST(a0, 0); MB_PCI16_ST(a1, 1); MB_PCI16_ST(a2, 2); MB_PCI16_ST(a3, 3);
            oc_base += (int)vl;
          }
        }
        for (; ow < OW; ow++) {
          const int interior = 0;
          for (int oc_base = 0; oc_base < OC; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc_base));
            vint32m4_t a0 = bias ? __riscv_vle32_v_i32m4(bias + oc_base, vl)
                                 : __riscv_vmv_v_x_i32m4(0, vl);
            MB_PCI16_LOOP(
                a0 = __riscv_vwmacc_vx_i32m4(a0, MB_PCI16_X(0), w16, vl);)
            int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW + (size_t)oh * OW + ow;
            MB_PCI16_ST(a0, 0);
            oc_base += (int)vl;
          }
        }
      }
}
#undef MB_PCI16_X
#undef MB_PCI16_LOOP
#undef MB_PCI16_ST
