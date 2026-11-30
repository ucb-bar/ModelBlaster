/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV depthwise_conv2d_s8_pc, NCHW, per-channel requant
 *   (A25). Until now no backend had a curated kernel for this op, so the
 *   per-channel-depthwise FastDepth int8 build (A21 int8 variant) ran its 22
 *   depthwise layers on the scalar reference.
 *
 *   Vectorised over output columns. For each (n, c, oh) an int32 accumulator
 *   row starts at bias[c]; every in-bounds tap (kh, kw) adds
 *   input[ih, ow*SW + kw - PW] * weight[c, kh, kw] over the output columns
 *   whose input column is in range (strided int8 load, sign-extend to int16,
 *   vwmacc.vx into int32). The int32 sum is the reference's exactly (integer
 *   adds; order does not matter). Requant per channel, all lanes sharing the
 *   channel's (mult, shift):
 *     vsmul.vx (RNU)  = (acc * mult + 2^30) >> 31
 *     shift > 0:  vssra.vx (RNU) = (x + 2^(shift-1)) >> shift
 *     shift <= 0: vsll.vx by -shift
 *   then + output_offset, clamp, narrow -- the reference's arithmetic (vssra
 *   cannot overflow where the reference's int32 add could, which needs
 *   x > INT32_MAX - 2^(shift-1), out of reach for int8 depthwise sums).
 *   Symmetric quant only (input_offset = filter_offset = 0, as everywhere in
 *   this tree); other offsets, or rows wider than MB_DW_PC_MAX_OW, take a
 *   scalar path identical to the reference. Gate: tests/test_rvv_f16_a25_kernels.py. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#define MB_DW_PC_MAX_OW 2048

static void mb_dw_pc_scalar(const int8_t *input, const int8_t *weight,
                            const int32_t *bias, int8_t *output,
                            int N, int C, int IH, int IW, int KH, int KW,
                            int SH, int SW, int PH, int PW,
                            int input_offset, int filter_offset, int output_offset,
                            const int32_t *output_multiplier, const int32_t *output_shift,
                            int activation_min, int activation_max) {
    int OH = (IH + 2 * PH - KH) / SH + 1;
    int OW = (IW + 2 * PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++) {
        int32_t mult = output_multiplier[c], shift = output_shift[c];
        for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
            int32_t acc = bias ? bias[c] : 0;
            for (int kh = 0; kh < KH; kh++) {
                int ih = oh * SH - PH + kh;
                if (ih < 0 || ih >= IH) continue;
                for (int kw = 0; kw < KW; kw++) {
                    int iw = ow * SW - PW + kw;
                    if (iw < 0 || iw >= IW) continue;
                    acc += ((int32_t)input[(((size_t)n * C + c) * IH + ih) * IW + iw] + input_offset)
                         * ((int32_t)weight[((size_t)c * KH + kh) * KW + kw] + filter_offset);
                }
            }
            int64_t prod = ((int64_t)acc * (int64_t)mult + (1LL << 30)) >> 31;
            int32_t v;
            if (shift > 0) v = ((int32_t)prod + (1 << (shift - 1))) >> shift;
            else v = ((int32_t)prod) << (-shift);
            v += output_offset;
            if (v < activation_min) v = activation_min;
            if (v > activation_max) v = activation_max;
            output[(((size_t)n * C + c) * OH + oh) * OW + ow] = (int8_t)v;
        }
    }
}

void kernel_depthwise_conv2d_s8_pc(const int8_t *input, const int8_t *weight,
                                   const int32_t *bias, int8_t *output,
                                   int N, int C, int IH, int IW,
                                   int KH, int KW, int SH, int SW, int PH, int PW,
                                   int input_offset, int filter_offset,
                                   int output_offset,
                                   const int32_t *output_multiplier,
                                   const int32_t *output_shift,
                                   int activation_min, int activation_max) {
    const int OH = (IH + 2 * PH - KH) / SH + 1;
    const int OW = (IW + 2 * PW - KW) / SW + 1;
    if (input_offset != 0 || filter_offset != 0 || OW > MB_DW_PC_MAX_OW || OW <= 0) {
        mb_dw_pc_scalar(input, weight, bias, output, N, C, IH, IW, KH, KW, SH, SW,
                        PH, PW, input_offset, filter_offset, output_offset,
                        output_multiplier, output_shift, activation_min, activation_max);
        return;
    }
    int32_t acc_row[MB_DW_PC_MAX_OW];
    const ptrdiff_t sstride = (ptrdiff_t)SW;
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const int8_t *in_plane = input + ((size_t)n * C + c) * IH * IW;
            int8_t *out_plane = output + ((size_t)n * C + c) * OH * OW;
            const int8_t *wc = weight + (size_t)c * KH * KW;
            const int32_t b = bias ? bias[c] : 0;
            const int32_t mult = output_multiplier[c], shift = output_shift[c];
            for (int oh = 0; oh < OH; oh++) {
                size_t vl;
                for (int ow = 0; ow < OW; ow += (int)vl) {
                    vl = __riscv_vsetvl_e32m4((size_t)(OW - ow));
                    __riscv_vse32_v_i32m4(acc_row + ow, __riscv_vmv_v_x_i32m4(b, vl), vl);
                }
                for (int kh = 0; kh < KH; kh++) {
                    const int ih = oh * SH - PH + kh;
                    if (ih < 0 || ih >= IH) continue;
                    const int8_t *irow = in_plane + (size_t)ih * IW;
                    for (int kw = 0; kw < KW; kw++) {
                        const int off = kw - PW;                 /* iw = ow*SW + off */
                        int lo = 0;
                        if (off < 0) lo = (-off + SW - 1) / SW;
                        int hi = OW - 1;
                        if ((long)hi * SW + off > IW - 1) {
                            long t = (long)(IW - 1 - off);
                            hi = t < 0 ? -1 : (int)(t / SW);
                        }
                        const int16_t wv = (int16_t)wc[kh * KW + kw];
                        for (int ow = lo; ow <= hi; ow += (int)vl) {
                            const size_t n_elem = (size_t)(hi + 1 - ow);
                            vl = __riscv_vsetvl_e32m4(n_elem);
                            size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
                            vint8m1_t x8 = __riscv_vlse8_v_i8m1(
                                irow + (ptrdiff_t)ow * SW + off, sstride, vl8);
                            size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
                            vint16m2_t x16 = __riscv_vsext_vf2_i16m2(x8, vl16);
                            vint32m4_t a = __riscv_vle32_v_i32m4(acc_row + ow, vl);
                            a = __riscv_vwmacc_vx_i32m4(a, wv, x16, vl);
                            __riscv_vse32_v_i32m4(acc_row + ow, a, vl);
                        }
                    }
                }
                int8_t *orow = out_plane + (size_t)oh * OW;
                for (int ow = 0; ow < OW; ow += (int)vl) {
                    const size_t n_elem = (size_t)(OW - ow);
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    vint32m4_t a = __riscv_vle32_v_i32m4(acc_row + ow, vl);
                    vint32m4_t sc = __riscv_vsmul_vx_i32m4(a, mult, __RISCV_VXRM_RNU, vl);
                    if (shift > 0)
                        sc = __riscv_vssra_vx_i32m4(sc, (size_t)shift, __RISCV_VXRM_RNU, vl);
                    else
                        sc = __riscv_vsll_vx_i32m4(sc, (size_t)(-shift), vl);
                    sc = __riscv_vadd_vx_i32m4(sc, output_offset, vl);
                    sc = __riscv_vmax_vx_i32m4(sc, activation_min, vl);
                    sc = __riscv_vmin_vx_i32m4(sc, activation_max, vl);
                    size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
                    vint16m2_t r16 = __riscv_vncvt_x_x_w_i16m2(sc, vl16);
                    size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
                    vint8m1_t r8 = __riscv_vncvt_x_x_w_i8m1(r16, vl8);
                    __riscv_vse8_v_i8m1(orow + ow, r8, vl8);
                }
            }
        }
    }
}
