/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV int8 -> _Float16 dequantize, bit-exact (A25). The
 *   reference computes out[i] = (_Float16)((float)in[i] * scale): one fp32
 *   multiply, then ONE rounding at the fp16 store. This kernel reproduces that
 *   chain: widen int8 -> int16 (vsext.vf2), int16 -> fp32 (vfwcvt.f.x.v, exact),
 *   multiply in fp32 (vfmul.vf, RNE), narrow to fp16 (vfncvt.f.f.w, RNE).
 *
 *   It replaces a numeric_drift version that rounded `scale` to fp16 and
 *   multiplied in fp16. That rounds twice (scale, then product) and the error
 *   in the fp16 scale (up to 2^-11 relative) is systematic across a whole
 *   tensor: on FastDepth-224 mixed it moved the model output by 2.31 LSB, the
 *   spike verify gate (MB_DRIFT_ATOL=2) rejected it, and because verify starts
 *   from an all-curated baseline it also knocked add_f16 and add_s8 back to
 *   reference_impl. Same algorithm as kernels/rvv/rvv_cast_i8_to_f16_direct.c
 *   (which K1/rvv_x60 already picks); Zvfh implies Zve32f, so the fp32 vector
 *   datapath exists on every core this backend targets.
 *
 *   One vsetvl per element width, all from the same element count: e8m1,
 *   e16m2 and e32m4 have the same SEW/LMUL ratio, so the three vl values are
 *   equal (see rvv_cast_i8_to_f16_direct.c for the GCC 13.2 vtype and GCC 14.3
 *   AVL-chaining issues this pattern avoids). */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_cast_i8_to_f16(const int8_t *in, _Float16 *out,
                           int n, float scale) {
    int i = 0;
    size_t vl;
    for (; i < n; i += (int)vl) {
        const size_t n_elem = (size_t)(n - i);
        vl = __riscv_vsetvl_e8m1(n_elem);
        size_t vl8 = vl;
        size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
        size_t vl32 = __riscv_vsetvl_e32m4(n_elem);
        vint8m1_t v8 = __riscv_vle8_v_i8m1(in + i, vl8);
        vint16m2_t v16 = __riscv_vsext_vf2_i16m2(v8, vl16);
        vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4(v16, vl32);
        vf = __riscv_vfmul_vf_f32m4(vf, scale, vl32);
        vfloat16m2_t vh = __riscv_vfncvt_f_f_w_f16m2(vf, vl16);
        __riscv_vse16_v_f16m2(out + i, vh, vl16);
    }
}
