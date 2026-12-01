/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV relu6_s8 for the rvv_f16 backend (A25). Same kernel
 *   as kernels/rvv/rvv_relu6_s8_direct.c, which rvv_x60 already inherits but
 *   rvv_f16 does not (its curated lineage is rvv_f16 only), so the FireSim
 *   mixed FastDepth build ran its 25 relu6_s8 ops on the scalar reference.
 *   Integer clamp to [0, qmax], exactly the reference's
 *   `if (v < 0) v = 0; if (v > qmax) v = qmax;`. qmax above 127 can never
 *   bind on int8 data and is clamped to 127 first, so it cannot wrap when
 *   narrowed to int8 (the rvv/ file would wrap it). */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_relu6_s8(const int8_t *input, int8_t *output, int n, int qmax) {
    const int8_t hi = (int8_t)(qmax > 127 ? 127 : (qmax < -128 ? -128 : qmax));
    int i = 0;
    size_t vl;
    for (; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vint8m8_t v = __riscv_vle8_v_i8m8(input + i, vl);
        v = __riscv_vmax_vx_i8m8(v, 0, vl);
        v = __riscv_vmin_vx_i8m8(v, hi, vl);
        __riscv_vse8_v_i8m8(output + i, v, vl);
    }
}
