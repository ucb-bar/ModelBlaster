/* source: curated */
/* algorithm: rvv_pc_i16w */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Per-channel int8 conv for Saturn (RVV), NCHW
 * activations, IHWOC weights ([IC][KH][KW][OC], weight_layout="ihwoc").
 * (v1 of this file, a direct port of the per-tensor tiled kernel, is in git
 * cb9b8f3.)
 *
 *  * OC-vectorised GEMM with output-pixel register tiling: each weight vector
 *    (one tap, vl output channels) is reused by T output pixels. LMUL follows OC:
 *    OC <= VLMAX(e32m2) (16 at VLEN 256) -> e32m2 accumulators, T = 8 pixels;
 *    otherwise e32m4, T = 4. VLEN-agnostic (spike defaults to VLEN 128).
 *  * Weights pre-widened to int16 once per call, so the inner loop is one
 *    vwmacc.vx (e16 -> e32) per (tap, pixel): on Saturn D128 the int32-result
 *    multiply-accumulate retires DLEN/32 = 4 lanes/cycle, this loop's ceiling.
 *  * The input is copied once into a zero-padded NCHW scratch (vector copies), so
 *    the MAC loop has no bounds checks (the zero point is 0 in every
 *    ModelBlaster int8 extract; nonzero offsets take the scalar path).
 *  * Per-channel requantize in vector registers: vsmul.vv (RNU) with the per-OC
 *    multiplier, vssra.vv (RNU) with the per-OC shift = the reference's
 *    (acc*M + 2^30) >> 31 then (x + 2^(s-1)) >> s; vmax/vmin clamp; narrows.
 *    No mask-producing compares at SEW >= 32 and no .vi shifts at e64 (Saturn
 *    byte-split VRF and ZextImm5 bugs). The old per-channel kernel (`direct`)
 *    requantised in scalar code: the 2.1x it lost to per-tensor.
 * A shift outside [0,31], nonzero offsets or an oversized layer take the scalar
 * path (same arithmetic). */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
#define MB_RQ_OLD_INTRIN 1
#define __riscv_vsmul_vv_i32m4(a, b, rm, vl) __riscv_vsmul_vv_i32m4(a, b, vl)
#define __riscv_vssra_vv_i32m4(a, b, rm, vl) __riscv_vssra_vv_i32m4(a, b, vl)
#define __riscv_vsmul_vv_i32m2(a, b, rm, vl) __riscv_vsmul_vv_i32m2(a, b, vl)
#define __riscv_vssra_vv_i32m2(a, b, rm, vl) __riscv_vssra_vv_i32m2(a, b, vl)
#define __riscv_vnclip_wv_i16m1(a, b, rm, vl) __riscv_vnclip_wv_i16m1(a, b, vl)
#define __riscv_vnclip_wv_i16m2(a, b, rm, vl) __riscv_vnclip_wv_i16m2(a, b, vl)
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif

#ifndef MB_PCI16_WMAX
#define MB_PCI16_WMAX (512 * 1024)   /* int16 weight elements (1 MiB) */
#endif
#ifndef MB_PCI16_PADMAX
#define MB_PCI16_PADMAX (512 * 1024) /* padded input bytes */
#endif
static int16_t mb_pci16_w[MB_PCI16_WMAX] __attribute__((aligned(64)));
static int8_t mb_pci16_pad[MB_PCI16_PADMAX] __attribute__((aligned(64)));
static uint16_t mb_pci16_sh16[4096];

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

static void mb_pci16_copy(int8_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
        d += vl; s += vl; n -= vl;
    }
}

static void mb_pci16_zero(int8_t *d, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vmv_v_x_i8m8(0, vl), vl);
        d += vl; n -= vl;
    }
}

/* MAC loop over (ic, kh, kw) for one tile; `xp` = padded input at (ic 0, row
 * oh*SH, col ow*SW); per tap the T scalars are xr[t*SW]. */
#define MB_PCI16_MAC(LM, BODY)                                                    \
    for (int ic = 0; ic < IC; ic++) {                                             \
        const int8_t *xi = xp + (size_t)ic * plane;                               \
        const int16_t *wq = mb_pci16_w + (size_t)ic * KH * KW * OC + oc_base;     \
        for (int kh = 0; kh < KH; kh++) {                                         \
            const int8_t *xr = xi + (size_t)kh * IWp;                             \
            for (int kw = 0; kw < KW; kw++, wq += OC, xr++) {                     \
                vint16m##LM##_t w16 = __riscv_vle16_v_i16m##LM(wq, vl);           \
                BODY                                                              \
            }                                                                     \
        }                                                                         \
    }

/* Per-tap MAC block in inline asm: ONE vsetvli per tap for the weight load and
 * all T widening MACs. With the backend's --param=vsetvl-strategy=simple (needed:
 * the default fused strategy emits unit-stride accesses under a vtype whose SEW !=
 * EEW, and the racing planner hung on FireSim with it, job 4144) the compiler
 * would put a vsetvli before every vwmacc; this keeps the hot loop tight. */
#define MB_PCI16_MAC_ASM(BLOCK)                                                   \
    for (int ic = 0; ic < IC; ic++) {                                             \
        const int8_t *xi = xp + (size_t)ic * plane;                               \
        const int16_t *wq = mb_pci16_w + (size_t)ic * KH * KW * OC + oc_base;     \
        for (int kh = 0; kh < KH; kh++) {                                         \
            const int8_t *xr = xi + (size_t)kh * IWp;                             \
            for (int kw = 0; kw < KW; kw++, wq += OC, xr++) { BLOCK }             \
        }                                                                         \
    }
#define MB_X(T) ((long)xr[(T) * SW])
#define MB_PCI16_T4_M4                                                            \
    { vint16m2_t w_;                                                              \
      __asm__ volatile("vsetvli zero, %5, e16, m2, ta, ma\n\t"                   \
                       "vle16.v %4, (%6)\n\t"                                     \
                       "vwmacc.vx %0, %7, %4\n\t" "vwmacc.vx %1, %8, %4\n\t"      \
                       "vwmacc.vx %2, %9, %4\n\t" "vwmacc.vx %3, %10, %4\n\t"     \
                       : "+vr"(a0), "+vr"(a1), "+vr"(a2), "+vr"(a3), "=&vr"(w_)   \
                       : "r"(vl), "r"(wq), "r"(MB_X(0)), "r"(MB_X(1)),            \
                         "r"(MB_X(2)), "r"(MB_X(3)) : "memory"); }
#define MB_PCI16_T8_M2                                                            \
    { vint16m1_t w_;                                                              \
      __asm__ volatile("vsetvli zero, %9, e16, m1, ta, ma\n\t"                   \
                       "vle16.v %8, (%10)\n\t"                                    \
                       "vwmacc.vx %0, %11, %8\n\t" "vwmacc.vx %1, %12, %8\n\t"    \
                       "vwmacc.vx %2, %13, %8\n\t" "vwmacc.vx %3, %14, %8\n\t"    \
                       "vwmacc.vx %4, %15, %8\n\t" "vwmacc.vx %5, %16, %8\n\t"    \
                       "vwmacc.vx %6, %17, %8\n\t" "vwmacc.vx %7, %18, %8\n\t"    \
                       : "+vr"(a0), "+vr"(a1), "+vr"(a2), "+vr"(a3),              \
                         "+vr"(a4), "+vr"(a5), "+vr"(a6), "+vr"(a7), "=&vr"(w_)   \
                       : "r"(vl), "r"(wq), "r"(MB_X(0)), "r"(MB_X(1)),            \
                         "r"(MB_X(2)), "r"(MB_X(3)), "r"(MB_X(4)), "r"(MB_X(5)),  \
                         "r"(MB_X(6)), "r"(MB_X(7)) : "memory"); }

#define MB_PCI16_ACC(A, LM2, T) \
    A = __riscv_vwmacc_vx_i32m##LM2(A, (int16_t)xr[(T) * SW], w16, vl);

/* requant: vsmul.vv (RNU, e32) then vnclip.wv (RNU rounding shift + saturating
 * narrow to int16 in one op), clamp at e16, narrow to int8, strided NCHW store. */
#define MB_PCI16_RQ(A, LM2, LM, LM1, T) do {                                      \
        vint32m##LM2##_t _a = __riscv_vsmul_vv_i32m##LM2(A, vm, __RISCV_VXRM_RNU, vl); \
        vint16m##LM##_t _h = __riscv_vnclip_wv_i16m##LM(_a, vs, __RISCV_VXRM_RNU, vl); \
        if (output_offset) _h = __riscv_vadd_vx_i16m##LM(_h, (int16_t)output_offset, vl); \
        _h = __riscv_vmax_vx_i16m##LM(_h, (int16_t)activation_min, vl);           \
        _h = __riscv_vmin_vx_i16m##LM(_h, (int16_t)activation_max, vl);           \
        __riscv_vsse8_v_i8m##LM1(op + (T), (ptrdiff_t)OH * OW,                    \
            __riscv_vncvt_x_x_w_i8m##LM1(_h, vl), vl);                            \
    } while (0)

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
    const int IHp = IH + 2 * PH, IWp = IW + 2 * PW;
    const size_t plane = (size_t)IHp * IWp;
    int ok = input_offset == 0 && filter_offset == 0 && R * (size_t)OC <= MB_PCI16_WMAX
             && plane * IC <= MB_PCI16_PADMAX;
    if (OC > 4096) ok = 0;
    for (int oc = 0; ok && oc < OC; oc++) {
        if (output_shift[oc] < 0 || output_shift[oc] > 31) ok = 0;
        else mb_pci16_sh16[oc] = (uint16_t)output_shift[oc];
    }
    if (!ok) {
        mb_pci16_scalar(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW,
                        PH, PW, input_offset, filter_offset, output_offset,
                        output_multiplier, output_shift, activation_min, activation_max);
        return;
    }
    /* widen weights once (IHWOC order kept). Hand-written so every vector memory
     * op runs under a vtype whose SEW equals its EEW (compilers emit "vle8 under
     * e16" here, or with GCC 13 an illegal "vsext.vf2 under e8"). */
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
    for (int n = 0; n < N; n++) {
        /* zero-padded NCHW copy of this image */
        const int8_t *xin = input + (size_t)n * IC * IH * IW;
        if (PH == 0 && PW == 0) {
            mb_pci16_copy(mb_pci16_pad, xin, (size_t)IC * IH * IW);
        } else {
            mb_pci16_zero(mb_pci16_pad, plane * IC);
            for (int c = 0; c < IC; c++)
                for (int h = 0; h < IH; h++)
                    mb_pci16_copy(mb_pci16_pad + (size_t)c * plane + (size_t)(h + PH) * IWp + PW,
                                  xin + ((size_t)c * IH + h) * IW, (size_t)IW);
        }
        int8_t *out_n = output + (size_t)n * OC * OH * OW;
        if ((size_t)OC <= __riscv_vsetvlmax_e32m2()) {
          /* small OC: m2 accumulators, 8-pixel tile (one OC block covers all) */
          for (int oc_base = 0; oc_base < OC; ) {
            const size_t vl = __riscv_vsetvl_e32m2((size_t)(OC - oc_base));
            for (int oh = 0; oh < OH; oh++) {
                int ow = 0;
                for (; ow + 8 <= OW; ow += 8) {
                    const int8_t *xp = mb_pci16_pad + (size_t)oh * SH * IWp + (size_t)ow * SW;
                    vint32m2_t a0 = bias ? __riscv_vle32_v_i32m2(bias + oc_base, vl) : __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                    MB_PCI16_MAC_ASM(MB_PCI16_T8_M2)
                    vint32m2_t vm = __riscv_vle32_v_i32m2(output_multiplier + oc_base, vl);
                    vuint16m1_t vs = __riscv_vle16_v_u16m1(mb_pci16_sh16 + oc_base, vl);
                    int8_t *op = out_n + (size_t)oc_base * OH * OW + (size_t)oh * OW + ow;
                    MB_PCI16_RQ(a0, 2, 1, f2, 0); MB_PCI16_RQ(a1, 2, 1, f2, 1);
                    MB_PCI16_RQ(a2, 2, 1, f2, 2); MB_PCI16_RQ(a3, 2, 1, f2, 3);
                    MB_PCI16_RQ(a4, 2, 1, f2, 4); MB_PCI16_RQ(a5, 2, 1, f2, 5);
                    MB_PCI16_RQ(a6, 2, 1, f2, 6); MB_PCI16_RQ(a7, 2, 1, f2, 7);
                }
                for (; ow < OW; ow++) {
                    const int8_t *xp = mb_pci16_pad + (size_t)oh * SH * IWp + (size_t)ow * SW;
                    vint32m2_t a0 = bias ? __riscv_vle32_v_i32m2(bias + oc_base, vl) : __riscv_vmv_v_x_i32m2(0, vl);
                    MB_PCI16_MAC(1, MB_PCI16_ACC(a0, 2, 0))
                    vint32m2_t vm = __riscv_vle32_v_i32m2(output_multiplier + oc_base, vl);
                    vuint16m1_t vs = __riscv_vle16_v_u16m1(mb_pci16_sh16 + oc_base, vl);
                    int8_t *op = out_n + (size_t)oc_base * OH * OW + (size_t)oh * OW + ow;
                    MB_PCI16_RQ(a0, 2, 1, f2, 0);
                }
            }
            oc_base += (int)vl;
          }
        } else {
            for (int oh = 0; oh < OH; oh++) {
                int ow = 0;
                for (; ow + 4 <= OW; ow += 4)
                    for (int oc_base = 0; oc_base < OC; ) {
                        const size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc_base));
                        const int8_t *xp = mb_pci16_pad + (size_t)oh * SH * IWp + (size_t)ow * SW;
                        vint32m4_t a0 = bias ? __riscv_vle32_v_i32m4(bias + oc_base, vl) : __riscv_vmv_v_x_i32m4(0, vl);
                        vint32m4_t a1 = a0, a2 = a0, a3 = a0;
                        MB_PCI16_MAC_ASM(MB_PCI16_T4_M4)
                        vint32m4_t vm = __riscv_vle32_v_i32m4(output_multiplier + oc_base, vl);
                        vuint16m2_t vs = __riscv_vle16_v_u16m2(mb_pci16_sh16 + oc_base, vl);
                        int8_t *op = out_n + (size_t)oc_base * OH * OW + (size_t)oh * OW + ow;
                        MB_PCI16_RQ(a0, 4, 2, 1, 0); MB_PCI16_RQ(a1, 4, 2, 1, 1);
                        MB_PCI16_RQ(a2, 4, 2, 1, 2); MB_PCI16_RQ(a3, 4, 2, 1, 3);
                        oc_base += (int)vl;
                    }
                for (; ow < OW; ow++)
                    for (int oc_base = 0; oc_base < OC; ) {
                        const size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc_base));
                        const int8_t *xp = mb_pci16_pad + (size_t)oh * SH * IWp + (size_t)ow * SW;
                        vint32m4_t a0 = bias ? __riscv_vle32_v_i32m4(bias + oc_base, vl) : __riscv_vmv_v_x_i32m4(0, vl);
                        MB_PCI16_MAC(2, MB_PCI16_ACC(a0, 4, 0))
                        vint32m4_t vm = __riscv_vle32_v_i32m4(output_multiplier + oc_base, vl);
                        vuint16m2_t vs = __riscv_vle16_v_u16m2(mb_pci16_sh16 + oc_base, vl);
                        int8_t *op = out_n + (size_t)oc_base * OH * OW + (size_t)oh * OW + ow;
                        MB_PCI16_RQ(a0, 4, 2, 1, 0);
                        oc_base += (int)vl;
                    }
            }
        }
    }
}
#undef MB_PCI16_MAC
#undef MB_PCI16_MAC_ASM
#undef MB_PCI16_T4_M4
#undef MB_PCI16_T8_M2
#undef MB_X
#undef MB_PCI16_ACC
#undef MB_PCI16_RQ
