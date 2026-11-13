/* source: curated */
/* algorithm: rvv4 */
/* accuracy_class: bit_exact */
/* origin: racing-opt-rvv (2026-11-13). linear_s8_pc (weights [N][K]) for the M=1
 * racing-planner GEMVs: four output rows share each input-vector load
 * (vwmul.vv e8 -> e16, vwadd.wv into e32 accumulators), one vredsum per row at
 * the end; per-channel Q0.31 requant in scalar (N <= 256 values). Same integer
 * sums and requant as the reference (exact). */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

static inline int8_t mb_l4_rq(int32_t acc, int32_t mult, int32_t shift, int off, int lo, int hi)
{
    int64_t p = ((int64_t)acc * (int64_t)mult + (1LL << 30)) >> 31;
    int32_t s = (int32_t)p;
    if (shift > 0) s = (int32_t)(((int64_t)s + ((int64_t)1 << (shift - 1))) >> shift);
    else if (shift < 0) s <<= -shift;
    s += off;
    if (s < lo) s = lo;
    if (s > hi) s = hi;
    return (int8_t)s;
}

static inline int32_t mb_l4_red(vint32m4_t a)
{
    size_t vm = __riscv_vsetvlmax_e32m4();
    vint32m1_t z = __riscv_vmv_s_x_i32m1(0, 1);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(a, z, vm));
}

void kernel_linear_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int M, int K, int N,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    if (input_offset || filter_offset) {   /* not produced by the racing extract; reference path */
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                int32_t acc = bias ? bias[n] : 0;
                for (int k = 0; k < K; k++)
                    acc += ((int32_t)input[(size_t)m*K + k] + input_offset) *
                           ((int32_t)weight[(size_t)n*K + k] + filter_offset);
                output[(size_t)m*N + n] = mb_l4_rq(acc, output_multiplier[n], output_shift[n],
                                                   output_offset, activation_min, activation_max);
            }
        return;
    }
    const size_t vm = __riscv_vsetvlmax_e32m4();
    for (int m = 0; m < M; m++) {
        const int8_t *x = input + (size_t)m * K;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const int8_t *w0 = weight + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            vint32m4_t a0 = __riscv_vmv_v_x_i32m4(0, vm), a1 = a0, a2 = a0, a3 = a0;
            for (int k = 0; k < K; ) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(K - k));
                vint8m1_t xv = __riscv_vle8_v_i8m1(x + k, vl);
                a0 = __riscv_vwadd_wv_i32m4_tu(a0, a0, __riscv_vwmul_vv_i16m2(xv, __riscv_vle8_v_i8m1(w0 + k, vl), vl), vl);
                a1 = __riscv_vwadd_wv_i32m4_tu(a1, a1, __riscv_vwmul_vv_i16m2(xv, __riscv_vle8_v_i8m1(w1 + k, vl), vl), vl);
                a2 = __riscv_vwadd_wv_i32m4_tu(a2, a2, __riscv_vwmul_vv_i16m2(xv, __riscv_vle8_v_i8m1(w2 + k, vl), vl), vl);
                a3 = __riscv_vwadd_wv_i32m4_tu(a3, a3, __riscv_vwmul_vv_i16m2(xv, __riscv_vle8_v_i8m1(w3 + k, vl), vl), vl);
                k += (int)vl;
            }
            int32_t s[4] = { mb_l4_red(a0), mb_l4_red(a1), mb_l4_red(a2), mb_l4_red(a3) };
            for (int j = 0; j < 4; j++)
                output[(size_t)m * N + n + j] = mb_l4_rq(s[j] + (bias ? bias[n + j] : 0),
                    output_multiplier[n + j], output_shift[n + j], output_offset,
                    activation_min, activation_max);
        }
        for (; n < N; n++) {
            const int8_t *w0 = weight + (size_t)n * K;
            vint32m4_t a0 = __riscv_vmv_v_x_i32m4(0, vm);
            for (int k = 0; k < K; ) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(K - k));
                vint8m1_t xv = __riscv_vle8_v_i8m1(x + k, vl);
                a0 = __riscv_vwadd_wv_i32m4_tu(a0, a0, __riscv_vwmul_vv_i16m2(xv, __riscv_vle8_v_i8m1(w0 + k, vl), vl), vl);
                k += (int)vl;
            }
            output[(size_t)m * N + n] = mb_l4_rq(mb_l4_red(a0) + (bias ? bias[n] : 0),
                output_multiplier[n], output_shift[n], output_offset, activation_min, activation_max);
        }
    }
}
