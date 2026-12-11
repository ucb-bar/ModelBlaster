/* source: curated */
/* algorithm: rvv */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Integer-only channel concat: each input is
 * copied (identity map) or requantized with vsmul.vx (RNU) + vssra.vx (RNU) +
 * clamp, the exact integer replacement of cat2_c1_s8's float32 per-input
 * requant found and verified for every input byte by pipeline/fuse_upcat.py. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
#define __riscv_vsmul_vx_i32m8(a, b, rm, vl) __riscv_vsmul_vx_i32m8(a, b, vl)
#define __riscv_vssra_vx_i32m8(a, b, rm, vl) __riscv_vssra_vx_i32m8(a, b, vl)
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif
static void mb_cati_part(int8_t *d, const int8_t *s, size_t n, int id, int m, int sh, int lo, int hi)
{
    while (n) {
        if (id) {
            size_t vl = __riscv_vsetvl_e8m8(n);
            __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
            d += vl; s += vl; n -= vl;
        } else {
            size_t vl = __riscv_vsetvl_e8m2(n);
            vint32m8_t a = __riscv_vsext_vf4_i32m8(__riscv_vle8_v_i8m2(s, vl), vl);
            a = __riscv_vsmul_vx_i32m8(a, m, __RISCV_VXRM_RNU, vl);
            if (sh) a = __riscv_vssra_vx_i32m8(a, (size_t)sh, __RISCV_VXRM_RNU, vl);
            a = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(a, lo, vl), hi, vl);
            __riscv_vse8_v_i8m2(d, __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(a, vl), vl), vl);
            d += vl; s += vl; n -= vl;
        }
    }
}
void kernel_cat2_c1_s8_i(const int8_t *in0, int c0, int id0, int m0, int s0,
                         const int8_t *in1, int c1, int id1, int m1, int s1,
                         int8_t *output, int N, int H, int W,
                         int activation_min, int activation_max)
{
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");
    const size_t hw = (size_t)H * W;
    for (int n = 0; n < N; n++) {
        int8_t *o = output + (size_t)n * (c0 + c1) * hw;
        mb_cati_part(o, in0 + (size_t)n * c0 * hw, (size_t)c0 * hw, id0, m0, s0, activation_min, activation_max);
        mb_cati_part(o + (size_t)c0 * hw, in1 + (size_t)n * c1 * hw, (size_t)c1 * hw, id1, m1, s1, activation_min, activation_max);
    }
}
