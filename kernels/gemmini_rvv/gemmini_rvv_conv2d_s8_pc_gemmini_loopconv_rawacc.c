/* source: curated */
/* algorithm: gemmini_loopconv_rawacc */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Gemmini-NATIVE convolution (the hardware
 * loop_conv_ws unroller: hardware zero padding, hardware im2col, weights and
 * input DMA'd straight from NHWC / HWIO DRAM) with a raw int32 accumulator
 * drain and an integer per-output-channel requantize on Saturn (RVV).
 *
 * WHY RAW INT32 AND NOT GEMMINI'S OWN SCALED MVOUT
 * -----------------------------------------------
 * On the DefaultGemminiConfig bitstream Gemmini's output scale is ONE fp32
 * multiplier per mvout with round-half-to-even. That is (a) a float requant
 * between int8 layers and (b) a single scalar per layer, so it cannot express
 * per-channel quantisation at all. ModelBlaster's int8 contract is the integer
 * two-stage requantize (acc*M + 2^30) >> 31, then a rounding right shift. So
 * the accumulator is drained at full width (mvout with the acc read_full bit)
 * and requantised with vsmul.vv (RNU) + vssra.vv (RNU) -- exactly that
 * arithmetic, per channel -- which keeps the result BIT-EXACT and the data
 * path integer-only.
 *
 * HOW THE RAW DRAIN WORKS (and the invariant it depends on)
 * --------------------------------------------------------
 * loop_conv_ws (LoopConv.scala) has no full-width store. Its hardware store
 * stage skips when the output DRAM address is 0, and its accumulator region
 * (ex_c_addr_start / ld_bias_addr_start) toggles between the two halves of
 * the accumulator (ACC_ROWS/2 each) on every loop whose output address is
 * NON-zero. Spike's libgemmini toggles C on output != 0 and D on bias != 0.
 * To keep hardware and spike on the same accumulator half, every tile group is
 * issued exactly like gemmini.h's tiled_conv (bias on the first k-tile, output
 * on the last), but the last k-tile's "output" is a SINK buffer (the loop still adds och to it) with
 * out_stride 0 and store stride 0: the hardware writes its (discarded) scaled
 * int8 there, and the real result is then read out of the accumulator half
 * that loop used with explicit full-width mvouts. The half is tracked in
 * software (mb_lc_c_row), which mirrors the hardware register exactly as long
 * as THIS FILE is the only issuer of loop_conv_ws in the binary (true for the
 * gemmini_rvv target: no other gemmini_rvv kernel uses loop_conv_ws). Both the
 * hardware register and the software mirror start at 0 at reset.
 *
 * Acc layout used by the loop (LoopConv.scala / sp_tiled_conv):
 *   row = half + (och/DIM)*batches*orows*ocols + b*orows*ocols + orow*ocols + ocol
 *
 * PIPELINE: tile group t+1 is issued to Gemmini before the CPU requantises
 * group t (two drain buffers), so RVV requant overlaps Gemmini compute.
 *
 * LAYOUTS: input/output NHWC (act_layouts=("nhwc",)); weight HWIO
 * [KH][KW][IC][OC] (weight_layout="hwio", packed at codegen). Square kernels,
 * SH==SW, PH==PW, zero input/filter offsets. Anything else, or a shift outside
 * [0,31], takes a scalar NHWC path with the same arithmetic. */

#include "mb_loopconv_impl.h"

void kernel_conv2d_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    const mb_lc_x_t x = { IC, OC, 1, 0, 0, 0, -128, 127, 0, 0, 0, 0, IW, 0, (IW + 2*PW - KW) / SW + 1, 0, 0, 0.0f };
    mb_lc_conv(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
               input_offset, filter_offset, output_offset, output_multiplier, output_shift,
               activation_min, activation_max, &x);
}
