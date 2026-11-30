/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV relu6_f16 (A25). The reference is kernel_relu6 with
 *   _Float16 storage: float v = input[i]; if (v < 0) v = 0; if (v > 6) v = 6;
 *   output[i] = v. Both comparisons are done with masks, not vfmax/vfmin,
 *   because the reference keeps -0.0 (-0.0 < 0 is false) while
 *   vfmax(-0.0, +0.0) returns +0.0. A NaN fails both comparisons; on RISC-V
 *   the reference's f16 -> f32 conversion (fcvt.s.h) turns any NaN into the
 *   canonical NaN, so NaN lanes store 0x7E00. Bit-for-bit equal to the
 *   reference over all 65536 inputs, NaNs included
 *   (tests/test_rvv_f16_a25_kernels.py). Safe for input == output. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_relu6_f16(const _Float16 *input, _Float16 *output, int n) {
    int i = 0;
    size_t vl;
    for (; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e16m8((size_t)(n - i));
        vfloat16m8_t v = __riscv_vle16_v_f16m8(input + i, vl);
        vbool2_t lt0 = __riscv_vmflt_vf_f16m8_b2(v, (_Float16)0.0f, vl);
        vbool2_t gt6 = __riscv_vmfgt_vf_f16m8_b2(v, (_Float16)6.0f, vl);
        v = __riscv_vfmerge_vfm_f16m8(v, (_Float16)0.0f, lt0, vl);
        vbool2_t nan = __riscv_vmfne_vv_f16m8_b2(v, v, vl);
        v = __riscv_vfmerge_vfm_f16m8(v, (_Float16)6.0f, gt6, vl);
        vuint16m8_t b = __riscv_vreinterpret_v_f16m8_u16m8(v);
        b = __riscv_vmerge_vxm_u16m8(b, 0x7E00, nan, vl);
        __riscv_vse16_v_u16m8((uint16_t *)(output + i), b, vl);
    }
}
