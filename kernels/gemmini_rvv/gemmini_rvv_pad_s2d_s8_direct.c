/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Zero pad + 2x2 space-to-depth of the C=1 model
 * input into NHWC 4 channels: out[i][j][dy*2+dx] = Xpad[2i+dy][2j+dx]. Unit-stride
 * segment accesses only (strided element accesses measured several cycles per
 * element on this Saturn build): each pair of padded input rows is loaded as
 * even/odd column fields (vlseg2e8) and written as 4-field pixels (vsseg4e8).
 * The padded rows are staged in a small zero-filled row buffer. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <riscv_vector.h>
static int8_t mb_s2d_rows[2][4096 + 64] __attribute__((aligned(64)));
void kernel_pad_s2d_s8(const int8_t *input, int8_t *output, int H, int W, int P, int Hs, int Ws)
{
    const size_t Wp2 = (size_t)Ws * 2;   /* padded row width actually used */
    if (Wp2 > 4096) {   /* scalar fallback */
        for (int i = 0; i < Hs; i++)
            for (int j = 0; j < Ws; j++)
                for (int q = 0; q < 4; q++) {
                    int r = 2 * i + q / 2 - P, c = 2 * j + q % 2 - P;
                    output[((size_t)i * Ws + j) * 4 + q] =
                        (r >= 0 && r < H && c >= 0 && c < W) ? input[(size_t)r * W + c] : 0;
                }
        return;
    }
    for (int i = 0; i < Hs; i++) {
        for (int dy = 0; dy < 2; dy++) {
            int8_t *rb = mb_s2d_rows[dy];
            const int r = 2 * i + dy - P;
            memset(rb, 0, Wp2);
            if (r >= 0 && r < H) {
                int c0 = P, n = W;              /* input col c lands at padded col c + P */
                if (c0 + n > (int)Wp2) n = (int)Wp2 - c0;
                if (n > 0) memcpy(rb + c0, input + (size_t)r * W, (size_t)n);
            }
        }
        int8_t *o = output + (size_t)i * Ws * 4;
        for (size_t j = 0; j < (size_t)Ws; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)Ws - j);
            vint8m1x2_t a = __riscv_vlseg2e8_v_i8m1x2(mb_s2d_rows[0] + 2 * j, vl);
            vint8m1x2_t b = __riscv_vlseg2e8_v_i8m1x2(mb_s2d_rows[1] + 2 * j, vl);
            vint8m1x4_t t = __riscv_vcreate_v_i8m1x4(
                __riscv_vget_v_i8m1x2_i8m1(a, 0), __riscv_vget_v_i8m1x2_i8m1(a, 1),
                __riscv_vget_v_i8m1x2_i8m1(b, 0), __riscv_vget_v_i8m1x2_i8m1(b, 1));
            __riscv_vsseg4e8_v_i8m1x4(o + 4 * j, t, vl);
            j += vl;
        }
    }
}
