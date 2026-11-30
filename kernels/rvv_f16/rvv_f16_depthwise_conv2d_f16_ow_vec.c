/* source: curated */
/* algorithm: ow_vec */
/* accuracy_class: bit_exact */
/* origin: depthwise_conv2d_f16, NCHW, vectorised over OUTPUT COLUMNS of one (n, c, oh) (K1 fp16
 *   task). The previous oc_vec kernel vectorised over channels: every tap was two strided gathers
 *   with a stride of one whole input plane (100 KB at 224x224), plus a strided scatter per output
 *   pixel -- about 50 M MAC/s on the X60 (FastDepth-224's 5x5 224x224x64 layer: 1586 ms).
 *
 *   Here one vector is a run of up to VLMAX(e32m8) output columns of one row. The fp32
 *   accumulators stay in registers across the KH*KW taps; each tap is ONE unit-stride (SW = 1) or
 *   short-stride (SW > 1) load of the input row and ONE vfwmacc.vf with the tap's weight. Edge taps
 *   (padding) use a vid-compare lane mask, a masked load (inactive lanes are not accessed) and a
 *   mask-undisturbed vfwmacc, i.e. exactly the reference's `continue` on out-of-bounds taps.
 *
 *   Bit-exact against the reference: per output pixel the fp32 accumulator starts at the bias and
 *   adds the taps in the reference's (kh, kw) order; each product of two fp16 values is exact in
 *   fp32 (22 significant bits), so the fused vfwmacc equals the reference's multiply-then-add; one
 *   rounding to fp16 at the store. Any N, C, IH, IW, K, S, P, VLEN. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_depthwise_conv2d_f16(const _Float16 *input, const _Float16 *weight,
                                 const _Float16 *bias, _Float16 *output,
                                 int N, int IC, int IH, int IW, int OC,
                                 int KH, int KW, int SH, int SW,
                                 int PH, int PW)
{
    (void)IC;
    const int OH = (IH + 2 * PH - KH) / SH + 1;
    const int OW = (IW + 2 * PW - KW) / SW + 1;
    if (OH <= 0 || OW <= 0) return;
    const ptrdiff_t sstride = (ptrdiff_t)SW * (ptrdiff_t)sizeof(_Float16);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < OC; c++) {
            const _Float16 *plane = input + ((size_t)n * OC + c) * IH * IW;
            const _Float16 *wc = weight + (size_t)c * KH * KW;
            const float b = bias ? (float)bias[c] : 0.0f;
            _Float16 *oplane = output + ((size_t)n * OC + c) * OH * OW;
            for (int oh = 0; oh < OH; oh++) {
                size_t vl;
                for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
                    const size_t n_elem = (size_t)(OW - ow0);
                    vl = __riscv_vsetvl_e32m8(n_elem);
                    size_t vlh = __riscv_vsetvl_e16m4(n_elem);
                    const int last = ow0 + (int)vl - 1;
                    vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(b, vl);
                    vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        const _Float16 *row = plane + (size_t)ih * IW;
                        for (int kw = 0; kw < KW; kw++) {
                            const int num_lo = PW - kw;
                            int lo = (num_lo <= 0) ? 0 : (num_lo + SW - 1) / SW;
                            const int num_hi = IW - 1 - kw + PW;
                            if (num_hi < 0) continue;
                            int hi = num_hi / SW;
                            if (lo < ow0) lo = ow0;
                            if (hi > last) hi = last;
                            if (lo > hi) continue;
                            const _Float16 wv = wc[kh * KW + kw];
                            const _Float16 *base = row + (ptrdiff_t)ow0 * SW + kw - PW;
                            if (lo == ow0 && hi == last) {
                                vfloat16m4_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m4(base, vlh)
                                    : __riscv_vlse16_v_f16m4(base, sstride, vlh);
                                acc = __riscv_vfwmacc_vf_f32m8(acc, wv, x, vl);
                            } else {
                                vbool4_t m = __riscv_vmand_mm_b4(
                                    __riscv_vmsgeu_vx_u32m8_b4(lane, (uint32_t)(lo - ow0), vl),
                                    __riscv_vmsleu_vx_u32m8_b4(lane, (uint32_t)(hi - ow0), vl), vl);
                                vfloat16m4_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m4_m(m, base, vlh)
                                    : __riscv_vlse16_v_f16m4_m(m, base, sstride, vlh);
                                acc = __riscv_vfwmacc_vf_f32m8_mu(m, acc, wv, x, vl);
                            }
                        }
                    }
                    __riscv_vse16_v_f16m4(oplane + (size_t)oh * OW + ow0,
                                          __riscv_vfncvt_f_f_w_f16m4(acc, vlh), vlh);
                }
            }
        }
    }
}
