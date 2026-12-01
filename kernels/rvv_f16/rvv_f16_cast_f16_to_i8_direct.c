/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV _Float16 -> int8 quantize (A25). Reproduces the
 *   reference chain operation for operation:
 *     v = (float)in[i] * inv_scale          vfwcvt.f.f.v (exact) + vfmul.vf (RNE)
 *     q = (int32_t)(v >= 0 ? v + 0.5f : v - 0.5f)
 *                                            vmfge mask, vfsub/vfadd.vf (RNE),
 *                                            vfcvt.rtz.x.f.v (truncate)
 *     out[i] = clamp(q, -128, 127)           vmax/vmin, two vncvt narrows
 *   The +-0.5 add is a real fp32 add, as in the reference, so values whose
 *   v + 0.5f rounds up (e.g. v = 0.5 - 2^-25 -> 1.0) round the same way.
 *   Out-of-range and NaN: the scalar reference compiles to fcvt.w.s rtz, which
 *   saturates (NaN -> INT32_MAX); vfcvt.rtz.x.f.v saturates identically, so the
 *   clamp gives the same int8 in both. -0.0 takes the v >= 0 branch in both.
 *   The golden simulator (sign(x) * floor(|x| + 0.5) in float32) agrees with
 *   this on every finite input.
 *
 *   One vsetvl per element width from the same element count; e8m1 / e16m2 /
 *   e32m4 share SEW/LMUL, so the vl values are equal. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_cast_f16_to_i8(const _Float16 *in, int8_t *out,
                           int n, float inv_scale) {
    int i = 0;
    size_t vl;
    for (; i < n; i += (int)vl) {
        const size_t n_elem = (size_t)(n - i);
        vl = __riscv_vsetvl_e16m2(n_elem);
        size_t vl16 = vl;
        size_t vl32 = __riscv_vsetvl_e32m4(n_elem);
        size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
        vfloat16m2_t h = __riscv_vle16_v_f16m2(in + i, vl16);
        vfloat32m4_t v = __riscv_vfwcvt_f_f_v_f32m4(h, vl32);
        v = __riscv_vfmul_vf_f32m4(v, inv_scale, vl32);
        vbool8_t ge = __riscv_vmfge_vf_f32m4_b8(v, 0.0f, vl32);
        vfloat32m4_t t = __riscv_vfsub_vf_f32m4(v, 0.5f, vl32);
        t = __riscv_vfadd_vf_f32m4_mu(ge, t, v, 0.5f, vl32);
        vint32m4_t q = __riscv_vfcvt_rtz_x_f_v_i32m4(t, vl32);
        q = __riscv_vmax_vx_i32m4(q, -128, vl32);
        q = __riscv_vmin_vx_i32m4(q, 127, vl32);
        vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(q, vl16);
        vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl8);
        __riscv_vse8_v_i8m1(out + i, q8, vl8);
    }
}
