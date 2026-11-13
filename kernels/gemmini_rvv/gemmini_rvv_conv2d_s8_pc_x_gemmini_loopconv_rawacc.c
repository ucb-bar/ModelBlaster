/* source: curated */
/* algorithm: gemmini_loopconv_rawacc */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). conv2d_s8_pc_x = conv2d_s8_pc whose input is read
 * with pixel stride in_pstride and whose output is written with pixel stride
 * out_pstride, optionally nearest-upsampled x2 in the store addressing and passed
 * through an exact integer second requantize (pipeline/fuse_upcat.py folds
 * cat2_c1_s8(upsample(a), s) into these fields). Same Gemmini loop_conv_ws +
 * raw int32 drain + RVV integer requant as the conv2d_s8_pc kernel. The caller
 * passes input/output pointers already offset to the channel slice. s2d != 0:
 * the input is read through a 2x2 space-to-depth view (stride-2 conv rewritten as
 * stride 1 by fuse_upcat s2d_stride2; see mb_loopconv_impl.h). */
#include "mb_loopconv_impl.h"

void kernel_conv2d_s8_pc_x(const int8_t *input, const int8_t *weight,
                           const int32_t *bias, int8_t *output,
                           int N, int IC, int IH, int IW, int OC,
                           int KH, int KW, int SH, int SW, int PH, int PW,
                           int input_offset, int filter_offset, int output_offset,
                           const int32_t *output_multiplier,
                           const int32_t *output_shift,
                           int activation_min, int activation_max,
                           int in_pstride, int out_pstride, int up,
                           int rq2, int rq2_mult, int rq2_shift, int rq2_min, int rq2_max,
                           int s2d, int s2d_ih, int s2d_iw, int s2d_p,
                           int in_pitch, int in_halo, int out_pitch, int native,
                           int gscale_bits, int grelu)
{
    mb_lc_x_t x = { in_pstride, out_pstride, up, rq2, rq2_mult, rq2_shift, rq2_min, rq2_max,
                          s2d, s2d_ih, s2d_iw, s2d_p,
                          in_pitch, in_halo, out_pitch, native, grelu, 0.0f };
    union { int32_t i; float f; } gs = { gscale_bits };
    x.gscale = gs.f;
    mb_lc_conv(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
               input_offset, filter_offset, output_offset, output_multiplier, output_shift,
               activation_min, activation_max, &x);
}
