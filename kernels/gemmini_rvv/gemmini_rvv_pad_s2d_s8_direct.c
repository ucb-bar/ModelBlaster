/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Zero pad + 2x2 space-to-depth of the C=1 model
 * input into NHWC 4 channels: out[i][j][dy*2+dx] = Xpad[2i+dy][2j+dx]. One pass
 * over a 12-20 KB image; RVV strided stores (stride 4 B) per output row. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
void kernel_pad_s2d_s8(const int8_t *input, int8_t *output, int H, int W, int P, int Hs, int Ws)
{
    for (size_t i = 0; i < (size_t)Hs * Ws * 4; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)Hs * Ws * 4 - i);
        __riscv_vse8_v_i8m8(output + i, __riscv_vmv_v_x_i8m8(0, vl), vl);
        i += vl;
    }
    for (int i = 0; i < Hs; i++)
        for (int dy = 0; dy < 2; dy++) {
            const int r = 2 * i + dy - P;
            if (r < 0 || r >= H) continue;
            for (int dx = 0; dx < 2; dx++) {
                /* output column j takes input column c = 2j + dx - P */
                int j0 = (P - dx + 1) / 2; if (j0 < 0) j0 = 0;      /* first j with c >= 0 */
                int j1 = (W - 1 + P - dx) / 2; if (j1 > Ws - 1) j1 = Ws - 1;
                for (int j = j0; j <= j1; ) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)(j1 - j + 1));
                    vint8m8_t v = __riscv_vlse8_v_i8m8(input + (size_t)r * W + (2 * j + dx - P), 2, vl);
                    __riscv_vsse8_v_i8m8(output + ((size_t)i * Ws + j) * 4 + dy * 2 + dx, 4, v, vl);
                    j += (int)vl;
                }
            }
        }
}
