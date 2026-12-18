/* source: curated */
/* algorithm: gemmini_tb */
/* accuracy_class: bit_exact */
/* origin: racing-opt isolated targets (2026-11-13). Channel slice [coff, coff+C) of an
 * NHWC tensor (C_total channels) -> NCHW planes, done BY GEMMINI (Gemmini-only target,
 * no V): for each group of <= 16 channels, out[c][p] = sum_k I[c][k] * X[p][k], i.e. a
 * loop_ws matmul with A = a 16x16 identity, B = the NHWC pixels read with the
 * transposer (B_transpose: B^T rows = pixels, stride C_total) and C = the NCHW planes
 * (row stride H*W). The int8 store goes through Gemmini's output scale with an fp32
 * scale of exactly 1.0 and no activation, so every byte is copied unchanged (acc =
 * x, x * 1.0 = x, no rounding, inside int8). J (pixels) is tiled so a tile's
 * accumulator rows fit one accumulator half. Unsupported shapes: scalar copy. */
#include <stdint.h>
#include <stddef.h>
#include <gemmini.h>

static const elem_t mb_tb_eye[DIM * DIM] __attribute__((aligned(64))) = {
#define MB_TB_R(i) [(i) * DIM + (i)] = 1,
    MB_TB_R(0) MB_TB_R(1) MB_TB_R(2) MB_TB_R(3) MB_TB_R(4) MB_TB_R(5) MB_TB_R(6) MB_TB_R(7)
    MB_TB_R(8) MB_TB_R(9) MB_TB_R(10) MB_TB_R(11) MB_TB_R(12) MB_TB_R(13) MB_TB_R(14) MB_TB_R(15)
#undef MB_TB_R
};

void kernel_nhwc_to_nchw_slice_s8(const int8_t *input, int8_t *output, int N, int C_total,
                                  int coff, int C, int H, int W)
{
    const size_t HW = (size_t)H * W;
    if (DIM != 16 || HW < DIM || C_total > 65535) {
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
                for (size_t p = 0; p < HW; p++)
                    output[((size_t)n * C + c) * HW + p] = input[((size_t)n * HW + p) * C_total + coff + c];
        return;
    }
#ifndef MB_UNIT_USERMODE
    asm volatile("csrs mstatus, %0" : : "r"(0x18000) : "memory");
#endif
    gemmini_flush(0);
    asm volatile("fence" ::: "memory");
    gemmini_extended_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0, 1, false, true);
    /* config_st with the fp32 scale bits of 1.0 (the vendored gemmini_params.h types
     * acc_scale_t as a Q31 integer; the fixed3 bitstream's scale unit is fp32) */
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, ((uint64_t)NO_ACTIVATION << 2) | CONFIG_ST,
                             ((uint64_t)0x3F800000u << 32) | (uint32_t)HW, k_CONFIG);
    gemmini_extended3_config_ld(DIM, MVIN_SCALE_IDENTITY, false, 0);                 /* A: eye */
    gemmini_extended3_config_ld((size_t)C_total, MVIN_SCALE_IDENTITY, false, 1);     /* B^T rows */
    gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);
    const size_t Jb = (HW + DIM - 1) / DIM;
    const size_t TJ = (ACC_ROWS / 2) / DIM;    /* J blocks per loop (1 I block) */
    for (int n = 0; n < N; n++)
        for (int c0 = 0; c0 < C; c0 += DIM) {
            const int Cg = C - c0 < DIM ? C - c0 : DIM;
            const elem_t *B = input + (size_t)n * HW * C_total + coff + c0;
            int8_t *O = output + ((size_t)n * C + c0) * HW;
            for (size_t j0 = 0; j0 < Jb; j0 += TJ) {
                const size_t J = Jb - j0 < TJ ? Jb - j0 : TJ;
                const size_t pad_J = (j0 + J == Jb) ? Jb * DIM - HW : 0;
                /* D = (void *)1 with no_bias: gemmini.h's convention for "no bias, do not
                 * accumulate onto the accumulator's old contents" (D == NULL accumulates) */
                sp_tiled_matmul_ws(mb_tb_eye, B + j0 * DIM * (size_t)C_total, (const void *)1, O + j0 * DIM,
                    MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, (scale_acc_t)1,
                    1, J, 1, (size_t)(DIM - Cg), pad_J, (size_t)(DIM - Cg),
                    DIM, (size_t)C_total, 0, HW,
                    false, true, false, false, true, true, NO_ACTIVATION, 0, 0);
            }
        }
    gemmini_fence();
}
