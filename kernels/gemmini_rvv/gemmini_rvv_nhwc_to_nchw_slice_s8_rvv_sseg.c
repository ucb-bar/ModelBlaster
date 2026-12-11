/* source: curated */
/* algorithm: rvv_sseg */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Channel slice [coff, coff+C) of an NHWC tensor
 * (C_total channels) -> NCHW planes. Groups of up to 8 channels are read with ONE
 * strided segment load (vlsseg<NF>e8, segment stride C_total) per vl pixels and
 * stored as NF unit-stride plane runs. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

#define MB_SLC_CASE(NF) case NF: {                                                  \
        vint8m1x##NF##_t t = __riscv_vlsseg##NF##e8_v_i8m1x##NF(src, (ptrdiff_t)C_total, vl); \
        for (int k = 0; k < NF; k++) {                                            \
            vint8m1_t v;                                                          \
            switch (k) {                                                          \
            case 0: v = __riscv_vget_v_i8m1x##NF##_i8m1(t, 0); break;             \
            case 1: v = __riscv_vget_v_i8m1x##NF##_i8m1(t, 1); break;             \
            default: v = mb_slc_get##NF(t, k); break;                             \
            }                                                                     \
            __riscv_vse8_v_i8m1(dst + (size_t)k * HW, v, vl);                     \
        }                                                                         \
    } break;

#define MB_SLC_GET(NF) static inline vint8m1_t mb_slc_get##NF(vint8m1x##NF##_t t, int k) { \
    switch (k) { MB_SLC_G##NF } return __riscv_vget_v_i8m1x##NF##_i8m1(t, 0); }
#define MB_SLC_G2
#define MB_SLC_G3 case 2: return __riscv_vget_v_i8m1x3_i8m1(t, 2);
#define MB_SLC_G4 case 2: return __riscv_vget_v_i8m1x4_i8m1(t, 2); case 3: return __riscv_vget_v_i8m1x4_i8m1(t, 3);
#define MB_SLC_G5 MB_SLC_GN(5, 2) MB_SLC_GN(5, 3) MB_SLC_GN(5, 4)
#define MB_SLC_G6 MB_SLC_GN(6, 2) MB_SLC_GN(6, 3) MB_SLC_GN(6, 4) MB_SLC_GN(6, 5)
#define MB_SLC_G7 MB_SLC_GN(7, 2) MB_SLC_GN(7, 3) MB_SLC_GN(7, 4) MB_SLC_GN(7, 5) MB_SLC_GN(7, 6)
#define MB_SLC_G8 MB_SLC_GN(8, 2) MB_SLC_GN(8, 3) MB_SLC_GN(8, 4) MB_SLC_GN(8, 5) MB_SLC_GN(8, 6) MB_SLC_GN(8, 7)
#define MB_SLC_GN(NF, K) case K: return __riscv_vget_v_i8m1x##NF##_i8m1(t, K);
MB_SLC_GET(2) MB_SLC_GET(3) MB_SLC_GET(4) MB_SLC_GET(5) MB_SLC_GET(6) MB_SLC_GET(7) MB_SLC_GET(8)

void kernel_nhwc_to_nchw_slice_s8(const int8_t *input, int8_t *output, int N, int C_total,
                                  int coff, int C, int H, int W)
{
    const size_t HW = (size_t)H * W;
    for (int n = 0; n < N; n++)
        for (int c0 = 0; c0 < C; c0 += 8) {
            const int nf = C - c0 < 8 ? C - c0 : 8;
            for (size_t p = 0; p < HW; ) {
                size_t vl = __riscv_vsetvl_e8m1(HW - p);
                const int8_t *src = input + ((size_t)n * HW + p) * C_total + coff + c0;
                int8_t *dst = output + ((size_t)n * C + c0) * HW + p;
                switch (nf) {
                case 1: __riscv_vse8_v_i8m1(dst, __riscv_vlse8_v_i8m1(src, (ptrdiff_t)C_total, vl), vl); break;
                MB_SLC_CASE(2) MB_SLC_CASE(3) MB_SLC_CASE(4) MB_SLC_CASE(5)
                MB_SLC_CASE(6) MB_SLC_CASE(7) MB_SLC_CASE(8)
                }
                p += vl;
            }
        }
}
#undef MB_SLC_CASE
#undef MB_SLC_GET
