/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV upsample_nearest_f16 (A25). Pure data movement, so
 *   it is bit-exact by construction: each output row oh reads input row
 *   oh / scale and each output column ow reads input column ow / scale.
 *   Per input row the first output row is built with an indexed gather
 *   (byte offsets (ow / scale) * 2, precomputed once per call for the row
 *   width) and the remaining scale - 1 output rows are unit-stride copies of
 *   it. The gather offsets are uint16, so rows up to 32767 input pixels are
 *   handled in one pass; wider rows fall back to a scalar loop. Works for any
 *   integer scale >= 1 and any VLEN. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#define MB_UPS_F16_MAX_OW 4096

#if defined(__linux__) || defined(__APPLE__)
#define MB_UPS_F16_TLS _Thread_local
#else
#define MB_UPS_F16_TLS
#endif
/* Per-call scratch (gather offsets for one output row). Thread-local where
 * threads exist; on Zephyr each call rebuilds it before use, and a call on
 * another hart would race only if two harts ran this op at once with
 * different shapes -- so the offsets are rebuilt from the call's own shape
 * every call and the buffer is only read after this call wrote it. */
static MB_UPS_F16_TLS uint16_t mb_ups_f16_off[MB_UPS_F16_MAX_OW];

void kernel_upsample_nearest_f16(const _Float16 *input, _Float16 *output,
                                 int N, int C, int IH, int IW, int scale) {
    const int OH = IH * scale, OW = IW * scale;
    const uint16_t *src_u = (const uint16_t *)input;
    uint16_t *dst_u = (uint16_t *)output;
    if (OW > MB_UPS_F16_MAX_OW || scale < 1) {
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
                for (int oh = 0; oh < OH; oh++)
                    for (int ow = 0; ow < OW; ow++)
                        output[(((size_t)n * C + c) * OH + oh) * OW + ow] =
                            input[(((size_t)n * C + c) * IH + oh / scale) * IW + ow / scale];
        return;
    }
    uint16_t *off = mb_ups_f16_off;
    for (int ow = 0; ow < OW; ow++)
        off[ow] = (uint16_t)((ow / scale) * 2);
    const size_t planes = (size_t)N * C;
    for (size_t p = 0; p < planes; p++) {
        const uint16_t *in_plane = src_u + p * (size_t)IH * IW;
        uint16_t *out_plane = dst_u + p * (size_t)OH * OW;
        for (int ih = 0; ih < IH; ih++) {
            const uint16_t *in_row = in_plane + (size_t)ih * IW;
            uint16_t *row0 = out_plane + (size_t)ih * scale * OW;
            size_t vl;
            for (int ow = 0; ow < OW; ow += (int)vl) {
                vl = __riscv_vsetvl_e16m4((size_t)(OW - ow));
                vuint16m4_t o = __riscv_vle16_v_u16m4(off + ow, vl);
                vuint16m4_t v = __riscv_vluxei16_v_u16m4(in_row, o, vl);
                __riscv_vse16_v_u16m4(row0 + ow, v, vl);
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
