/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: vectorized RVV linear_s8_pc (per-output-channel requant). Identical
 *   K-reduction to rvv_linear_s8_direct.c; the requantize tail reads
 *   output_multiplier[n] / output_shift[n] per output channel n.
 *
 *   No vector->scalar register move (vmv.x.s). The per-(m, n) reduction result
 *   is stored with a vl=1 vse32 into a small int32 row buffer and the Q0.31
 *   requantize runs afterwards over that buffer in scalar code. The earlier form
 *   (vredsum -> vmv.x.s -> scalar mul once per output element) hung Saturn
 *   (REFV256D128 dual Rocket, fixed3 bitstream) inside Octo-small's stem linear
 *   (M=512 K=512 N=384) on FireSim while passing on spike; see octo_numerics
 *   func notes. Integer arithmetic only, so results are unchanged bit for bit. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#define MB_LIN_NCHUNK 256

void kernel_linear_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int M, int K, int N,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max) {
    (void)input_offset; (void)filter_offset;   /* symmetric quant only */
    int32_t acc_row[MB_LIN_NCHUNK];
    const int step = 2 * (int)__riscv_vsetvlmax_e8m1();
    for (int m = 0; m < M; m++) {
        const int8_t *in_row = input + (size_t)m * K;
        for (int n0 = 0; n0 < N; n0 += MB_LIN_NCHUNK) {
            const int nc = (N - n0) < MB_LIN_NCHUNK ? (N - n0) : MB_LIN_NCHUNK;
            for (int j = 0; j < nc; j++) {
                const int n = n0 + j;
                size_t vl;
                vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, __riscv_vsetvlmax_e32m4());
                const int8_t *w_row = weight + (size_t)n * K;
                int k = 0;
                for (; k + step <= K; k += step) {
                    vl = __riscv_vsetvl_e8m1(K - k);
                    vint8m1_t va = __riscv_vle8_v_i8m1(in_row + k, vl);
                    vint8m1_t vb = __riscv_vle8_v_i8m1(w_row + k, vl);
                    vint16m2_t prod = __riscv_vwmul_vv_i16m2(va, vb, vl);
                    vacc = __riscv_vwadd_wv_i32m4(vacc, prod, vl);
                    va = __riscv_vle8_v_i8m1(in_row + k + vl, vl);
                    vb = __riscv_vle8_v_i8m1(w_row + k + vl, vl);
                    prod = __riscv_vwmul_vv_i16m2(va, vb, vl);
                    vacc = __riscv_vwadd_wv_i32m4(vacc, prod, vl);
                }
                for (; k < K; k += vl) {
                    vl = __riscv_vsetvl_e8m1(K - k);
                    vint8m1_t va = __riscv_vle8_v_i8m1(in_row + k, vl);
                    vint8m1_t vb = __riscv_vle8_v_i8m1(w_row + k, vl);
                    vint16m2_t prod = __riscv_vwmul_vv_i16m2(va, vb, vl);
                    vacc = __riscv_vwadd_wv_i32m4(vacc, prod, vl);
                }
                vint32m1_t vinit = __riscv_vmv_s_x_i32m1(0, 1);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(
                    vacc, vinit, __riscv_vsetvlmax_e32m4());
                __riscv_vse32_v_i32m1(&acc_row[j], vsum, 1);
            }
            for (int j = 0; j < nc; j++) {
                const int n = n0 + j;
                int32_t acc = acc_row[j];
                if (bias) acc += bias[n];
                /* per-output-channel Q0.31 requantize */
                int32_t mult = output_multiplier[n];
                int32_t shift = output_shift[n];
                int64_t prod = (int64_t)acc * (int64_t)mult;
                prod = (prod + (1LL << 30)) >> 31;
                int32_t scaled = (int32_t)prod;
                if (shift > 0) {
                    int32_t round = (1 << (shift - 1));
                    scaled = (scaled + round) >> shift;
                } else {
                    scaled = scaled << (-shift);
                }
                scaled += output_offset;
                if (scaled < activation_min) scaled = activation_min;
                if (scaled > activation_max) scaled = activation_max;
                output[(size_t)m * N + n] = (int8_t)scaled;
            }
        }
    }
}
