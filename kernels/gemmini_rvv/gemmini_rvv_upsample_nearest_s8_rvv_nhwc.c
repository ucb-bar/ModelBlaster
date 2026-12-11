/* source: curated */
/* algorithm: rvv_nhwc */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). NHWC nearest upsample (pure copy): each
 * input pixel's C bytes are replicated `scale` times along W to build one
 * output row, then the row is copied `scale-1` more times along H. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

static void mb_upn_copy(int8_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
        d += vl; s += vl; n -= vl;
    }
}

void kernel_upsample_nearest_s8(const int8_t *input, int8_t *output,
                                int N, int C, int IH, int IW, int scale)
{
    const int OH = IH * scale, OW = IW * scale;
    const size_t orow = (size_t)OW * C;
    for (int n = 0; n < N; n++)
        for (int ih = 0; ih < IH; ih++) {
            const int8_t *src = input + (((size_t)n * IH + ih) * IW) * C;
            int8_t *dst = output + (((size_t)n * OH + (size_t)ih * scale) * OW) * C;
            if (((size_t)C | (size_t)(uintptr_t)input | (size_t)(uintptr_t)output) % 8 == 0) {
                for (size_t w = 0; w < (size_t)C / 8; w++)
                    for (int k = 0; k < scale; k++)
                        for (size_t p = 0; p < (size_t)IW; ) {
                            size_t vl = __riscv_vsetvl_e64m8((size_t)IW - p);
                            vuint64m8_t v = __riscv_vlse64_v_u64m8(
                                (const void *)(src + p * C + 8 * w), (ptrdiff_t)C, vl);
                            __riscv_vsse64_v_u64m8(
                                (void *)(dst + (p * scale + k) * C + 8 * w),
                                (ptrdiff_t)C * scale, v, vl);
                            p += vl;
                        }
            } else {
                for (int iw = 0; iw < IW; iw++)
                    for (int k = 0; k < scale; k++)
                        mb_upn_copy(dst + ((size_t)iw * scale + k) * C, src + (size_t)iw * C, (size_t)C);
            }
            for (int k = 1; k < scale; k++) mb_upn_copy(dst + k * orow, dst, orow);
        }
}
