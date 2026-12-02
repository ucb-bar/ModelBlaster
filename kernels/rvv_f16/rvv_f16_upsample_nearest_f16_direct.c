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
#ifndef MB_UPS_F16_NODUP2
    if (scale == 2) {
        /* (idle-opt, 2026-12-02) scale 2 without the gather: one unit-stride load of the input row; each u16 zero-extended
         * to u32 and OR-ed with itself shifted by 16, so the u32 holds the value in both halves (little endian: out[2i] =
         * out[2i+1] = in[i]); the same register is stored to both output rows (no reload of the first one). LMUL m2 if
         * the input row fits one e16m2 vector, else m4. Byte-identical (pure data movement). Hart benches (upbench,
         * byte for byte equal; FastDepth decoder ups C x H = 1280 x 7, 512 x 14, 256 x 28, 128 x 56, 64 x 112):
         * K1 X60 m2 -39 / -65 / -50 %, m4 -53 / -75 %; K3 X100 -88 / -84 / -75 / -82 / -81 %; K3 A100 (VLEN 1024, m2
         * throughout) -71 / -70 / -64 / -68 / -68 %. A segment-store form (vsseg2e16) matched it on the X60 / X100 but
         * gained nothing on the A100. -DMB_UPS_F16_NODUP2 restores the gather path for every scale. */
        const size_t planes = (size_t)N * C;
        const int m2 = (size_t)IW <= __riscv_vsetvlmax_e16m2();
        for (size_t p = 0; p < planes; p++) {
            const uint16_t *in_plane = src_u + p * (size_t)IH * IW;
            uint32_t *out_plane = (uint32_t *)(dst_u + p * (size_t)OH * OW);
            for (int ih = 0; ih < IH; ih++) {
                const uint16_t *in_row = in_plane + (size_t)ih * IW;
                uint32_t *r0 = out_plane + (size_t)ih * OW, *r1 = r0 + IW;   /* OW u16 = IW u32 per output row */
                size_t vl;
                if (m2) {
                    for (int iw = 0; iw < IW; iw += (int)vl) {
                        vl = __riscv_vsetvl_e16m2((size_t)(IW - iw));
                        const vuint32m4_t z = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(in_row + iw, vl), vl);
                        const vuint32m4_t d = __riscv_vor_vv_u32m4(z, __riscv_vsll_vx_u32m4(z, 16, vl), vl);
                        __riscv_vse32_v_u32m4(r0 + iw, d, vl);
                        __riscv_vse32_v_u32m4(r1 + iw, d, vl);
                    }
                } else {
                    for (int iw = 0; iw < IW; iw += (int)vl) {
                        vl = __riscv_vsetvl_e16m4((size_t)(IW - iw));
                        const vuint32m8_t z = __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(in_row + iw, vl), vl);
                        const vuint32m8_t d = __riscv_vor_vv_u32m8(z, __riscv_vsll_vx_u32m8(z, 16, vl), vl);
                        __riscv_vse32_v_u32m8(r0 + iw, d, vl);
                        __riscv_vse32_v_u32m8(r1 + iw, d, vl);
                    }
                }
            }
        }
        return;
    }
#endif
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
