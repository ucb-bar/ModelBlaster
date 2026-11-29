/* Spike test: kernels/rvv/rvv_linear_s8_rvv_blis.c vs the linear_s8 reference (pipeline/reference_kernels.py) and
 * rvv_linear_s8_direct.c; outputs compared byte for byte; instret around each call (an instruction count, not
 * performance). Arguments: groups of "M K N offsets(0/1)". Build and run (from modelblaster/):
 *   riscv64-unknown-elf-gcc -O2 -march=rv64gcv -mabi=lp64d -I kernels/rvv -I runtime \
 *     -o /tmp/t tests/spike/rvv_linear_s8_blis_test.c
 *   spike --isa=rv64gcv_zicntr_zvl256b pk /tmp/t 1 2048 1 0 16 256 1024 0 33 9000 5 1   # also zvl128b / zvl512b */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>
#define kernel_linear_s8 kernel_linear_s8_direct
#include "rvv_linear_s8_direct.c"
#undef kernel_linear_s8
#define kernel_linear_s8 kernel_linear_s8_blis
#include "rvv_linear_s8_rvv_blis.c"
#undef kernel_linear_s8
static void ref(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int M, int K, int N,
                int input_offset, int filter_offset, int output_offset, int output_multiplier, int output_shift,
                int activation_min, int activation_max)
{
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int32_t acc = bias ? bias[n] : 0;
            for (int k = 0; k < K; k++) {
                int32_t in_v = (int32_t)input[m * K + k] + input_offset;
                int32_t w_v  = (int32_t)weight[n * K + k] + filter_offset;
                acc += in_v * w_v;
            }
            int64_t prod = (int64_t)acc * (int64_t)output_multiplier;
            prod = (prod + (1LL << 30)) >> 31;
            int32_t scaled = (int32_t)prod;
            if (output_shift > 0) {
                scaled = (int32_t)(((int64_t)scaled + ((int64_t)1 << (output_shift - 1))) >> output_shift);
            } else if (output_shift < 0) {
                scaled = scaled << (-output_shift);
            }
            scaled += output_offset;
            if (scaled < activation_min) scaled = activation_min;
            if (scaled > activation_max) scaled = activation_max;
            output[m * N + n] = (int8_t)scaled;
        }
    }
}
static inline uint64_t instret(void) { uint64_t v; __asm__ volatile("rdinstret %0" : "=r"(v)); return v; }
int main(int argc, char **argv)
{
    int bad = 0;
    printf("vlenb=%d\n", (int)__riscv_vsetvlmax_e8m1());
    for (int a = 1; a + 3 < argc; a += 4) {
        const int M = atoi(argv[a]), K = atoi(argv[a + 1]), N = atoi(argv[a + 2]), off = atoi(argv[a + 3]);
        int8_t *x = malloc((size_t)M * K + 1), *w = malloc((size_t)N * K + 1);
        int32_t *b = malloc(4 * (size_t)N);
        int8_t *o0 = malloc((size_t)M * N), *o1 = malloc((size_t)M * N), *o2 = malloc((size_t)M * N);
        srand(M * 131 + K * 7 + N);
        for (long i = 0; i < (long)M * K; i++) x[i] = (int8_t)(rand() % 256 - 128);
        for (long i = 0; i < (long)N * K; i++) w[i] = (int8_t)(rand() % 256 - 128);
        for (int i = 0; i < N; i++) b[i] = rand() % 20001 - 10000;
        const int ia = off ? 3 : 0, iw = off ? -2 : 0, mult = 1518500250, sh = 5 + K / 512, oo = off ? -4 : 1;
        ref(x, w, b, o0, M, K, N, ia, iw, oo, mult, sh, -128, 127);
        uint64_t t0 = instret();
        kernel_linear_s8_blis(x, w, b, o1, M, K, N, ia, iw, oo, mult, sh, -128, 127);
        uint64_t t1 = instret();
        kernel_linear_s8_direct(x, w, b, o2, M, K, N, ia, iw, oo, mult, sh, -128, 127);
        uint64_t t2 = instret();
        const int eb = memcmp(o0, o1, (size_t)M * N) != 0, ed = memcmp(o0, o2, (size_t)M * N) != 0;
        bad += eb;
        printf("M=%d K=%d N=%d off=%d blis_vs_ref=%s direct_vs_ref=%s instret_blis=%llu instret_direct=%llu\n", M, K,
               N, off, eb ? "DIFF" : "same", ed ? "DIFF" : "same", (unsigned long long)(t1 - t0),
               (unsigned long long)(t2 - t1));
        free(x); free(w); free(b); free(o0); free(o1); free(o2);
    }
    printf("RESULT blis_mismatching_shapes=%d\n", bad);
    return bad != 0;
}
