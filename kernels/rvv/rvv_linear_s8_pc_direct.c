/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV linear_s8_pc (per-output-channel requant), written in
 *   the same form as rvv_conv2d_s8_pc_direct.c: N-vectorized GEMM with a 4-row
 *   M tile. The [N, K] weights are transposed once per call into a static
 *   [K, N] workspace; for each k one weight vector (N lanes) is loaded and
 *   vwmacc'd with the scalar x[m, k] of each of the 4 tiled rows. Accumulators
 *   are drained with vse32 and requantized per output channel in scalar Q0.31,
 *   bit-exact vs the linear_s8_pc reference (integer arithmetic only).
 *
 *   WHY NOT A K-REDUCTION. The previous form (per (m, n): vle8/vwmul/vwadd over
 *   K, vredsum, vmv.x.s, scalar requant) hung the Rocket+Saturn REFV256D128
 *   (dual-rocket-saturn-gemmini-fixed3) bitstream on FireSim inside Octo-small
 *   linears (M=512 K=512 N=384 in a 2-layer build; with the vmv.x.s replaced by a
 *   vl=1 vse32, later at M=562 K=1536 N=384), deterministic per build, address-
 *   dependent (the same dispatch passes in the 1-layer build), passing on spike.
 *   The conv kernel's instruction mix (no reductions, no vector->scalar moves)
 *   never hung on the same bitstream, and the scalar reference ran the whole
 *   2-layer graph to completion at 0 LSB. Shapes over the workspace fall back to
 *   the scalar reference loop. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

/* Largest Octo-small linear is K*N = 1536*384 = 589824. */
#define MB_LIN_WT_MAX (1536 * 1024)
#define MB_LIN_TILE 4
static int8_t mb_lin_wt[MB_LIN_WT_MAX];
static int32_t mb_lin_drain[MB_LIN_TILE][64];   /* >= VLEN/32 * LMUL(4) lanes for VLEN<=512 */

static inline int32_t mb_lin_requant(int32_t acc, int32_t mult, int32_t shift) {
    int64_t prod = (int64_t)acc * (int64_t)mult;
    prod = (prod + (1LL << 30)) >> 31;
    int32_t scaled = (int32_t)prod;
    if (shift > 0) {
        int32_t round = (1 << (shift - 1));
        return (scaled + round) >> shift;
    }
    return scaled << (-shift);
}

void kernel_linear_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int M, int K, int N,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max) {
    (void)input_offset; (void)filter_offset;   /* symmetric quant only */
    if ((size_t)K * (size_t)N > MB_LIN_WT_MAX || __riscv_vsetvlmax_e32m4() > 64) {
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                int32_t acc = bias ? bias[n] : 0;
                for (int k = 0; k < K; k++)
                    acc += (int32_t)input[(size_t)m * K + k] * (int32_t)weight[(size_t)n * K + k];
                int32_t s = mb_lin_requant(acc, output_multiplier[n], output_shift[n]) + output_offset;
                if (s < activation_min) s = activation_min;
                if (s > activation_max) s = activation_max;
                output[(size_t)m * N + n] = (int8_t)s;
            }
        return;
    }
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            mb_lin_wt[(size_t)k * N + n] = weight[(size_t)n * K + k];

    for (int m0 = 0; m0 < M; m0 += MB_LIN_TILE) {
        const int mt = (M - m0) < MB_LIN_TILE ? (M - m0) : MB_LIN_TILE;
        const int8_t *x0 = input + (size_t)m0 * K;
        const int8_t *x1 = x0 + (mt > 1 ? K : 0);
        const int8_t *x2 = x0 + (mt > 2 ? 2 * (size_t)K : 0);
        const int8_t *x3 = x0 + (mt > 3 ? 3 * (size_t)K : 0);
        int n_base = 0;
        while (n_base < N) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(N - n_base));
            vint32m4_t a0, a1, a2, a3;
            if (bias != NULL) {
                a0 = __riscv_vle32_v_i32m4(bias + n_base, vl);
            } else {
                a0 = __riscv_vmv_v_x_i32m4(0, vl);
            }
            a1 = a0; a2 = a0; a3 = a0;
            for (int k = 0; k < K; k++) {
                vint8m1_t w8 = __riscv_vle8_v_i8m1(mb_lin_wt + (size_t)k * N + n_base, vl);
                vint16m2_t w16 = __riscv_vwadd_vx_i16m2(w8, 0, vl);
                a0 = __riscv_vwmacc_vx_i32m4(a0, (int16_t)x0[k], w16, vl);
                a1 = __riscv_vwmacc_vx_i32m4(a1, (int16_t)x1[k], w16, vl);
                a2 = __riscv_vwmacc_vx_i32m4(a2, (int16_t)x2[k], w16, vl);
                a3 = __riscv_vwmacc_vx_i32m4(a3, (int16_t)x3[k], w16, vl);
            }
            __riscv_vse32_v_i32m4(mb_lin_drain[0], a0, vl);
            __riscv_vse32_v_i32m4(mb_lin_drain[1], a1, vl);
            __riscv_vse32_v_i32m4(mb_lin_drain[2], a2, vl);
            __riscv_vse32_v_i32m4(mb_lin_drain[3], a3, vl);
            for (int t = 0; t < mt; t++) {
                int8_t *orow = output + (size_t)(m0 + t) * N;
                for (size_t lane = 0; lane < vl; lane++) {
                    int n = n_base + (int)lane;
                    int32_t s = mb_lin_requant(mb_lin_drain[t][lane],
                                               output_multiplier[n], output_shift[n]) + output_offset;
                    if (s < activation_min) s = activation_min;
                    if (s > activation_max) s = activation_max;
                    orow[n] = (int8_t)s;
                }
            }
            n_base += (int)vl;
        }
    }
}
