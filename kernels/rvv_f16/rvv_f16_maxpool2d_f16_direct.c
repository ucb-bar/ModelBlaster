/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV maxpool2d_f16 (A25). Vectorised over output columns:
 *   each output row starts at -65504 (the reference's NEG_HALF_INF) and every
 *   in-bounds tap (kh, kw) updates the columns whose input column is in range
 *   with a strided load (stride SW elements) and m = (v > m) ? v : m, written
 *   as vmfgt + vmerge rather than vfmax so that ties between -0.0 and +0.0
 *   keep the first value seen and a NaN never wins -- both exactly as the
 *   reference's `if (v > m) m = v`. Taps are visited in the reference's
 *   (kh, kw) order. Out-of-bounds taps are skipped (they never win in the
 *   reference either). Any N, C, IH, IW, K, S, P, D and any VLEN. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_maxpool2d_f16(const _Float16 *input, _Float16 *output,
                          int N, int C, int IH, int IW,
                          int KH, int KW, int SH, int SW,
                          int PH, int PW, int DH, int DW) {
    const int OH = (IH + 2 * PH - DH * (KH - 1) - 1) / SH + 1;
    const int OW = (IW + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
    const _Float16 NEG_HALF_INF = (_Float16)-65504.0f;
    const ptrdiff_t sstride = (ptrdiff_t)SW * (ptrdiff_t)sizeof(_Float16);
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const _Float16 *in_plane = input + ((size_t)n * C + c) * IH * IW;
            _Float16 *out_plane = output + ((size_t)n * C + c) * OH * OW;
            for (int oh = 0; oh < OH; oh++) {
                _Float16 *orow = out_plane + (size_t)oh * OW;
                size_t vl;
                for (int ow = 0; ow < OW; ow += (int)vl) {
                    vl = __riscv_vsetvl_e16m4((size_t)(OW - ow));
                    __riscv_vse16_v_f16m4(orow + ow,
                        __riscv_vfmv_v_f_f16m4(NEG_HALF_INF, vl), vl);
                }
                for (int kh = 0; kh < KH; kh++) {
                    const int ih = oh * SH - PH + kh * DH;
                    if (ih < 0 || ih >= IH) continue;
                    const _Float16 *irow = in_plane + (size_t)ih * IW;
                    for (int kw = 0; kw < KW; kw++) {
                        /* Columns ow with 0 <= ow*SW - PW + kw*DW < IW. */
                        const int off = kw * DW - PW;           /* iw = ow*SW + off */
                        int lo = 0;
                        if (off < 0) lo = (-off + SW - 1) / SW;
                        int hi = OW - 1;
                        if ((long)hi * SW + off > IW - 1) {
                            long t = (long)(IW - 1 - off);
                            hi = t < 0 ? -1 : (int)(t / SW);
                        }
                        for (int ow = lo; ow <= hi; ow += (int)vl) {
                            vl = __riscv_vsetvl_e16m4((size_t)(hi + 1 - ow));
                            vfloat16m4_t m = __riscv_vle16_v_f16m4(orow + ow, vl);
                            vfloat16m4_t v = __riscv_vlse16_v_f16m4(
                                irow + (ptrdiff_t)ow * SW + off, sstride, vl);
                            vbool4_t gt = __riscv_vmfgt_vv_f16m4_b4(v, m, vl);
                            m = __riscv_vmerge_vvm_f16m4(m, v, gt, vl);
                            __riscv_vse16_v_f16m4(orow + ow, m, vl);
                        }
                    }
                }
            }
        }
    }
}
