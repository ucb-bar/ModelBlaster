/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: racing-opt isolated targets (2026-11-13). Gemmini-only (no V) version of
 * the gemmini_rvv pad_s2d_s8 kernel: zero pad + 2x2 space-to-depth of the C=1 model
 * input into NHWC 4 channels, out[i][j][dy*2+dx] = Xpad[2i+dy][2j+dx]. Scalar Rocket
 * code working on 64-bit words: each pair of padded input rows is staged into two
 * aligned row buffers, then 8 bytes of each (4 column pairs) become 16 output bytes
 * (4 pixels) by interleaving 16-bit lanes. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
static uint64_t mb_s2dg_rows[2][(4096 + 64) / 8];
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
    const size_t pad8 = (Wp2 + 7) / 8 * 8;
    for (int i = 0; i < Hs; i++) {
        for (int dy = 0; dy < 2; dy++) {
            int8_t *rb = (int8_t *)mb_s2dg_rows[dy];
            const int r = 2 * i + dy - P;
            memset(rb, 0, pad8);
            if (r >= 0 && r < H) {
                int c0 = P, n = W;              /* input col c lands at padded col c + P */
                if (c0 + n > (int)Wp2) n = (int)Wp2 - c0;
                if (n > 0) memcpy(rb + c0, input + (size_t)r * W, (size_t)n);
            }
        }
        int8_t *o = output + (size_t)i * Ws * 4;
        const uint64_t *A = mb_s2dg_rows[0], *B = mb_s2dg_rows[1];
        size_t j = 0;
        if (((uintptr_t)o & 7) == 0) {
            uint64_t *o64 = (uint64_t *)o;
            for (; j + 4 <= (size_t)Ws; j += 4) {
                const uint64_t a = A[j / 4], b = B[j / 4];
                /* pixel k: (a16[k], b16[k]) -> u32 = a16 | b16 << 16 */
                o64[j / 2]     = (a & 0xFFFFull) | ((b & 0xFFFFull) << 16)
                               | (((a >> 16) & 0xFFFFull) << 32) | (((b >> 16) & 0xFFFFull) << 48);
                o64[j / 2 + 1] = ((a >> 32) & 0xFFFFull) | (((b >> 32) & 0xFFFFull) << 16)
                               | (((a >> 48) & 0xFFFFull) << 32) | (((b >> 48) & 0xFFFFull) << 48);
            }
        }
        const uint16_t *A16 = (const uint16_t *)A, *B16 = (const uint16_t *)B;
        for (; j < (size_t)Ws; j++) {
            const uint16_t a = A16[j], b = B16[j];
            o[4 * j + 0] = (int8_t)(a & 0xFF); o[4 * j + 1] = (int8_t)(a >> 8);
            o[4 * j + 2] = (int8_t)(b & 0xFF); o[4 * j + 3] = (int8_t)(b >> 8);
        }
    }
}
