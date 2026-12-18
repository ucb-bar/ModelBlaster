/* source: curated */
/* algorithm: gemmini_loopconv_rawacc */
/* accuracy_class: bit_exact */
/* origin: racing-opt isolated targets (2026-11-13). Gemmini-ONLY build of the
 * gemmini_rvv conv2d_s8_pc_x kernel (kernels/gemmini_rvv/mb_loopconv_impl.h,
 * compiled without the V extension: every RVV helper there has a scalar twin).
 * Same paths as gemmini_rvv: path C2 (scratchpad-resident implicit GEMM, hardware
 * loop_ws per tap, strided / upsampling mvouts), path B (loop_ws over the
 * zero-ring NHWC input read in place) and Gemmini native fp32 output scaling.
 * Differences on this target: 2x-upsample layers always take path C2 (4 strided
 * mvouts per row segment; the loop_ws alternative needs a CPU scatter), and the
 * second-hart RVV requant helper does not exist (it is only used by exact,
 * non-native layers). No float op between layers: Gemmini applies its fp32 scale
 * inside the accelerator. */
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
