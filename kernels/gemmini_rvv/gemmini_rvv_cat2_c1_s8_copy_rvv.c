/* source: curated */
/* algorithm: rvv */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Shared-scale (integer-only) NCHW channel concat:
 * per image, input i is ONE contiguous run of c_i*H*W bytes; copied with e8m8
 * unit-stride vector loads/stores. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
static void mb_ccopy(int8_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
        d += vl; s += vl; n -= vl;
    }
}
void kernel_cat2_c1_s8_copy(const int8_t *in0, int c0, const int8_t *in1, int c1,
                            int8_t *output, int N, int H, int W)
{
    const size_t hw = (size_t)H * W;
    for (int n = 0; n < N; n++) {
        int8_t *o = output + (size_t)n * (c0 + c1) * hw;
        mb_ccopy(o, in0 + (size_t)n * c0 * hw, (size_t)c0 * hw);
        mb_ccopy(o + (size_t)c0 * hw, in1 + (size_t)n * c1 * hw, (size_t)c1 * hw);
    }
}
