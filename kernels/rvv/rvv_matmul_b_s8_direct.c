/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: breadth-manip (Octo attention). Vectorised over the output columns N:
 *   int8 x int8 -> int16 (vwmul.vx) -> int32 accumulate (vwadd.wv), exact like the
 *   reference's int32 sum. transpose_b (Q @ K^T) first copies B^T into a static
 *   scratch so the inner loads are unit-stride. Requantise per element exactly as
 *   the reference: (float)acc (vfcvt, frm = RNE, Zephyr's reset value), * total
 *   (vfmul, IEEE), roundf = round-to-nearest-ties-away (vfcvt with RMM), clamp.
 *   No FMA anywhere, so every output is bit-identical to kernel_matmul_b_s8. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#define MB_MATMUL_B_SCRATCH (1u << 20)
static int8_t mb_matmul_b_bt[MB_MATMUL_B_SCRATCH];

void kernel_matmul_b_s8(const int8_t *a, const int8_t *b, int8_t *output,
                        int B, int M, int K, int N,
                        float scale_a, float scale_b, float scale_out,
                        int transpose_b, float scale_div,
                        int activation_min, int activation_max) {
    float total = (scale_a * scale_b) / (scale_out * scale_div);
    for (int bi = 0; bi < B; bi++) {
        const int8_t *ab = a + (long)bi * M * K;
        const int8_t *bb = b + (long)bi * K * N;
        int8_t *ob = output + (long)bi * M * N;
        const int8_t *bkn = bb;                 /* B as [K][N] */
        int strided = 0;
        if (transpose_b) {
            if ((size_t)K * (size_t)N <= MB_MATMUL_B_SCRATCH) {
                for (int j = 0; j < N; j++)
                    for (int k = 0; k < K; k++)
                        mb_matmul_b_bt[(size_t)k * N + j] = bb[(size_t)j * K + k];
                bkn = mb_matmul_b_bt;
            } else {
                strided = 1;
            }
        }
        for (int i = 0; i < M; i++) {
            const int8_t *arow = ab + (size_t)i * K;
            for (int j0 = 0; j0 < N; ) {
                size_t vl = __riscv_vsetvl_e32m4(N - j0);
                vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vl);
                for (int k = 0; k < K; k++) {
                    vint8m1_t vb = strided
                        ? __riscv_vlse8_v_i8m1(bb + (size_t)j0 * K + k, (ptrdiff_t)K, vl)
                        : __riscv_vle8_v_i8m1(bkn + (size_t)k * N + j0, vl);
                    vint16m2_t p = __riscv_vwmul_vx_i16m2(vb, arow[k], vl);
                    acc = __riscv_vwadd_wv_i32m4(acc, p, vl);
                }
                vfloat32m4_t f = __riscv_vfcvt_f_x_v_f32m4(acc, vl);
                f = __riscv_vfmul_vf_f32m4(f, total, vl);
                vint32m4_t q = __riscv_vfcvt_x_f_v_i32m4_rm(f, __RISCV_FRM_RMM, vl);
                q = __riscv_vmax_vx_i32m4(q, activation_min, vl);
                q = __riscv_vmin_vx_i32m4(q, activation_max, vl);
                vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(q, vl);
                vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
                __riscv_vse8_v_i8m1(ob + (size_t)i * N + j0, q8, vl);
                j0 += (int)vl;
            }
        }
    }
}
