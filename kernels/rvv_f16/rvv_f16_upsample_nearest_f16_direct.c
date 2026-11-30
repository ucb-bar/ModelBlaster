/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV upsample_nearest_f16 WITHOUT indexed loads (A27).
 *   Pure data movement, bit-exact by construction: output row oh reads input
 *   row oh / scale, output column ow reads input column ow / scale.
 *
 *   The previous version built each output row with an indexed gather
 *   (vluxei16, offsets (ow / scale) * 2). That gather gives wrong output on the
 *   FireSim Saturn tile (VLEN 256 / DLEN 128) although it is exact on spike and
 *   on the K1 X60 (PREDECLARE A27, Q384), so this version uses only unit-stride
 *   and strided accesses:
 *     scale == 2 (every model here): one unit-stride load of an input row
 *       chunk, each 16-bit element duplicated in-register by zero-extending to
 *       32 bits and OR-ing the value into the upper half (x | x << 16), the
 *       32-bit vector reinterpreted as twice as many 16-bit lanes (lane layout
 *       is little-endian within a register, so lanes come out x0 x0 x1 x1 ...),
 *       then one unit-stride 16-bit store -- no alignment requirement beyond 2.
 *     other scales: one unit-stride load, then `scale` strided stores (stride
 *       scale elements), one per phase.
 *   The other scale - 1 output rows are unit-stride copies of the first.
 *   Any N, C, IH, IW, integer scale >= 1, any VLEN. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_upsample_nearest_f16(const _Float16 *input, _Float16 *output,
                                 int N, int C, int IH, int IW, int scale) {
    const int OH = IH * scale, OW = IW * scale;
    const uint16_t *src_u = (const uint16_t *)input;
    uint16_t *dst_u = (uint16_t *)output;
    const size_t planes = (size_t)N * C;
    for (size_t p = 0; p < planes; p++) {
        const uint16_t *in_plane = src_u + p * (size_t)IH * IW;
        uint16_t *out_plane = dst_u + p * (size_t)OH * OW;
        for (int ih = 0; ih < IH; ih++) {
            const uint16_t *in_row = in_plane + (size_t)ih * IW;
            uint16_t *row0 = out_plane + (size_t)ih * scale * OW;
            size_t vl;
            if (scale == 2) {
                for (int iw = 0; iw < IW; iw += (int)vl) {
                    const size_t n_elem = (size_t)(IW - iw);
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
                    vuint16m2_t x = __riscv_vle16_v_u16m2(in_row + iw, vl16);
                    vuint32m4_t w = __riscv_vzext_vf2_u32m4(x, vl);
                    w = __riscv_vor_vv_u32m4(w, __riscv_vsll_vx_u32m4(w, 16, vl), vl);
                    vuint16m4_t d = __riscv_vreinterpret_v_u32m4_u16m4(w);
                    __riscv_vse16_v_u16m4(row0 + 2 * (size_t)iw, d, 2 * vl);
                }
            } else {
                const ptrdiff_t sstride = (ptrdiff_t)scale * (ptrdiff_t)sizeof(uint16_t);
                for (int iw = 0; iw < IW; iw += (int)vl) {
                    vl = __riscv_vsetvl_e16m4((size_t)(IW - iw));
                    vuint16m4_t x = __riscv_vle16_v_u16m4(in_row + iw, vl);
                    for (int ph = 0; ph < scale; ph++)
                        __riscv_vsse16_v_u16m4(row0 + (size_t)iw * scale + ph, sstride, x, vl);
                }
            }
            for (int r = 1; r < scale; r++) {
                uint16_t *rowr = row0 + (size_t)r * OW;
                for (int ow = 0; ow < OW; ow += (int)vl) {
                    vl = __riscv_vsetvl_e16m8((size_t)(OW - ow));
                    __riscv_vse16_v_u16m8(rowr + ow,
                                          __riscv_vle16_v_u16m8(row0 + ow, vl), vl);
                }
            }
        }
    }
}
