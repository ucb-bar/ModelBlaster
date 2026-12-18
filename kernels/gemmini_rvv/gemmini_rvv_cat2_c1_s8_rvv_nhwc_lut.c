/* source: curated */
/* algorithm: rvv_nhwc_lut */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). NHWC channel concat with per-input
 * requantize, for the gemmini_rvv target's NHWC islands. Same 256-entry table
 * per input as kernels/gemmini/gemmini_cat2_c1_s8_per_input_lut.c, built with
 * EXACTLY the reference expression (float32 roundf(v*scale_i/scale_out)), so
 * bit-exact by construction. NOTE (integer-only audit): the TABLE BUILD is 256
 * float ops per input per call, i.e. a float requant computed at run time; the
 * per-element path is an integer table lookup (vluxei8) or a plain copy when
 * the table is the identity. Under NHWC every output pixel is
 * [c0 bytes of in0][c1 bytes of in1]: segment-strided copies. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

static int mb_catn_lut(uint8_t lut[256], float scale_in, float scale_out, int lo, int hi)
{
    int identity = 1;
    for (int v = -128; v < 128; v++) {
        float f = (float)v * scale_in;
        int32_t q = (int32_t)roundf(f / scale_out);
        if (q < lo) q = lo;
        if (q > hi) q = hi;
        lut[(uint8_t)(int8_t)v] = (uint8_t)(int8_t)q;
        if (q != v) identity = 0;
    }
    return identity;
}

/* Copy P pixels of c bytes (src stride c) into dst with pixel stride ct,
 * optionally through the table. Strided element width = the largest of 8/4/2
 * bytes dividing c, ct and the dst offset (misaligned vector accesses fault). */
#define MB_CATN_STRIDED(EW, VT, LD, ST, SETVL, REI2B, REIB2) \
    for (size_t w = 0; w < c / EW; w++) {                                        \
        const int8_t *s = src + EW * w; int8_t *d = dst + EW * w;                \
        for (size_t p = 0; p < P; ) {                                            \
            size_t vl = SETVL(P - p);                                            \
            VT v = LD((const void *)(s + p * c), (ptrdiff_t)c, vl);              \
            if (!identity) {                                                     \
                vuint8m8_t b = REI2B(v);                                         \
                b = __riscv_vluxei8_v_u8m8(lut, b, vl * EW);                     \
                v = REIB2(b);                                                    \
            }                                                                    \
            ST((void *)(d + p * ct), (ptrdiff_t)ct, v, vl);                      \
            p += vl;                                                             \
        }                                                                        \
    }
static void mb_catn_part(int8_t *dst, size_t ct, const int8_t *src, size_t c,
                         size_t P, const uint8_t *lut, int identity)
{
    const size_t g = c | ct | (size_t)(uintptr_t)dst | (size_t)(uintptr_t)src;
    if (g % 8 == 0) {
        MB_CATN_STRIDED(8, vuint64m8_t, __riscv_vlse64_v_u64m8, __riscv_vsse64_v_u64m8,
            __riscv_vsetvl_e64m8, __riscv_vreinterpret_v_u64m8_u8m8, __riscv_vreinterpret_v_u8m8_u64m8)
        return;
    }
    if (g % 4 == 0) {
        MB_CATN_STRIDED(4, vuint32m8_t, __riscv_vlse32_v_u32m8, __riscv_vsse32_v_u32m8,
            __riscv_vsetvl_e32m8, __riscv_vreinterpret_v_u32m8_u8m8, __riscv_vreinterpret_v_u8m8_u32m8)
        return;
    }
    for (size_t p = 0; p < P; p++) {
        const int8_t *s = src + p * c; int8_t *d = dst + p * ct;
        for (size_t i = 0; i < c; ) {
            size_t vl = __riscv_vsetvl_e8m8(c - i);
            vuint8m8_t b = __riscv_vle8_v_u8m8((const uint8_t *)s + i, vl);
            if (!identity) b = __riscv_vluxei8_v_u8m8(lut, b, vl);
            __riscv_vse8_v_u8m8((uint8_t *)d + i, b, vl);
            i += vl;
        }
    }
}
#undef MB_CATN_STRIDED

void kernel_cat2_c1_s8(const int8_t *in0, int c0, float scale0, const int8_t *in1, int c1, float scale1,
                       int8_t *output, int N, int H, int W, float scale_out,
                       int activation_min, int activation_max)
{
    uint8_t lut0[256], lut1[256];
    const int id0 = mb_catn_lut(lut0, scale0, scale_out, activation_min, activation_max);
    const int id1 = mb_catn_lut(lut1, scale1, scale_out, activation_min, activation_max);
    const size_t P = (size_t)N * H * W, ct = (size_t)(c0 + c1);
    mb_catn_part(output, ct, in0, (size_t)c0, P, lut0, id0);
    mb_catn_part(output + c0, ct, in1, (size_t)c1, P, lut1, id1);
}
