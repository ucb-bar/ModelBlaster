/* source: curated */
/* algorithm: rvv_ow_lanes_taps */
/* accuracy_class: bit_exact */
/* origin: depthwise_conv2d_s8, NCHW, one vector = a run of OUTPUT COLUMNS of one (n, c, oh),
 *   accumulating in a VECTOR REGISTER (A27).
 *
 *   The previous version of this file kept the per-tile int32 accumulator in a stack scratch and
 *   did a vle32 / vmacc / vse32 round trip per tap, then requantized through e64m8 (vwmul.vx,
 *   vadd, vsra, vncvt). It is bit-exact on spike and on the K1 X60 but gives wrong output on the
 *   FireSim Saturn tile (VLEN 256 / DLEN 128): per-tensor int8 FastDepth max_abs_err 93 on 46893
 *   of 50176 elements, deterministic, and exact with only this op pinned to the reference
 *   (FireSim bisect, PREDECLARE A27). Isolation on the FPGA: vluxei_repro_v6.
 *
 *   This version has neither of those sequences:
 *     - the accumulator stays in a register across all taps of the tile. A tap whose in-bounds
 *       column range covers the whole tile is one unmasked (strided for SW > 1) load and a vmacc;
 *       a partial tap (image edges) uses a lane mask from vid compares, a MASKED load (inactive
 *       lanes are not accessed, so nothing outside the row is read) and a masked vmacc
 *       (mask-undisturbed), which leaves out-of-bounds columns untouched -- exactly the
 *       reference's `if (iw < 0 || iw >= IW) continue`.
 *     - requantize on the int32 datapath: vsmul.vx (RNU) = (acc*mult + 2^30) >> 31 (multipliers
 *       are >= 0, so vsmul's only saturation case cannot occur), then vssra.vx (RNU) for
 *       shift > 0 or vsll.vx for shift <= 0, + output_offset, clamp, narrow. Same arithmetic as
 *       the reference (vssra computes the rounding add without the reference's int32 overflow,
 *       which would need prod > INT32_MAX - 2^(shift-1), out of reach for int8 depthwise sums).
 *   Integer accumulation, so the tap order does not matter. Any N, C, IH, IW, K, S, P, VLEN.
 *   Gate: tests/test_rvv_f16_a25_kernels.py; FPGA: vluxei_repro_v6 / FastDepth int8 gate. */

#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

void kernel_depthwise_conv2d_s8(const int8_t *input, const int8_t *weight,
                                const int32_t *bias, int8_t *output,
                                int N, int C, int IH, int IW,
                                int KH, int KW, int SH, int SW, int PH, int PW,
                                int input_offset, int filter_offset,
                                int output_offset,
                                int output_multiplier, int output_shift,
                                int activation_min, int activation_max)
{
    const int OH = (IH + 2 * PH - KH) / SH + 1;
    const int OW = (IW + 2 * PW - KW) / SW + 1;
    if (OH <= 0 || OW <= 0) return;
    const ptrdiff_t sstride = (ptrdiff_t)SW;

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const int8_t *plane = input + ((size_t)n * C + c) * IH * IW;
            const int8_t *wc = weight + (size_t)c * KH * KW;
            const int32_t b = bias ? bias[c] : 0;
            int8_t *oplane = output + ((size_t)n * C + c) * OH * OW;

            for (int oh = 0; oh < OH; oh++) {
                size_t vl;
                for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
                    const size_t n_elem = (size_t)(OW - ow0);
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
                    const int last = ow0 + (int)vl - 1;
                    vint32m4_t acc = __riscv_vmv_v_x_i32m4(b, vl);
                    vuint32m4_t lane = __riscv_vid_v_u32m4(vl);

                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        const int8_t *row = plane + (size_t)ih * IW;
                        for (int kw = 0; kw < KW; kw++) {
                            /* in-bounds output columns: lo <= ow <= hi */
                            const int num_lo = PW - kw;
                            int lo = (num_lo <= 0) ? 0 : (num_lo + SW - 1) / SW;
                            const int num_hi = IW - 1 - kw + PW;
                            if (num_hi < 0) continue;
                            int hi = num_hi / SW;
                            if (lo < ow0) lo = ow0;
                            if (hi > last) hi = last;
                            if (lo > hi) continue;
                            const int32_t wv = (int32_t)wc[kh * KW + kw] + filter_offset;
                            /* lane j reads row[(ow0 + j)*SW + kw - PW] */
                            const int8_t *base = row + (ptrdiff_t)ow0 * SW + kw - PW;
                            if (lo == ow0 && hi == last) {
                                vint8m1_t v8 = (SW == 1)
                                    ? __riscv_vle8_v_i8m1(base, vl8)
                                    : __riscv_vlse8_v_i8m1(base, sstride, vl8);
                                vint32m4_t iv = __riscv_vsext_vf4_i32m4(v8, vl);
                                iv = __riscv_vadd_vx_i32m4(iv, input_offset, vl);
                                acc = __riscv_vmacc_vx_i32m4(acc, wv, iv, vl);
                            } else {
                                vbool8_t m = __riscv_vmand_mm_b8(
                                    __riscv_vmsgeu_vx_u32m4_b8(lane, (uint32_t)(lo - ow0), vl),
                                    __riscv_vmsleu_vx_u32m4_b8(lane, (uint32_t)(hi - ow0), vl), vl);
                                vint8m1_t v8 = (SW == 1)
                                    ? __riscv_vle8_v_i8m1_m(m, base, vl8)
                                    : __riscv_vlse8_v_i8m1_m(m, base, sstride, vl8);
                                vint32m4_t iv = __riscv_vsext_vf4_i32m4(v8, vl);
                                iv = __riscv_vadd_vx_i32m4(iv, input_offset, vl);
                                acc = __riscv_vmacc_vx_i32m4_mu(m, acc, wv, iv, vl);
                            }
                        }
                    }

                    vint32m4_t v = __riscv_vsmul_vx_i32m4(acc, output_multiplier,
                                                          __RISCV_VXRM_RNU, vl);
                    if (output_shift > 0)
                        v = __riscv_vssra_vx_i32m4(v, (size_t)output_shift, __RISCV_VXRM_RNU, vl);
                    else
                        v = __riscv_vsll_vx_i32m4(v, (size_t)(-output_shift), vl);
                    v = __riscv_vadd_vx_i32m4(v, output_offset, vl);
                    v = __riscv_vmax_vx_i32m4(v, activation_min, vl);
                    v = __riscv_vmin_vx_i32m4(v, activation_max, vl);
                    size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
                    vint16m2_t v16 = __riscv_vncvt_x_x_w_i16m2(v, vl16);
                    vint8m1_t o8 = __riscv_vncvt_x_x_w_i8m1(v16, vl8);
                    __riscv_vse8_v_i8m1(oplane + (size_t)oh * OW + ow0, o8, vl8);
                }
            }
        }
    }
}
