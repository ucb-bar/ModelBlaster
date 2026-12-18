/* source: curated */
/* algorithm: rocket_mul_eo */
/* accuracy_class: bit_exact */
/* origin: hand-written. linear_q for Rocket's early-out multiplier: rs1 is always the weight biased into [1, 255], so sum x*w = sum x*(w+128) - 128*sum x is exact.
 *         MEASURED (KU040 run 4): bit-exact but slower than the reference tile (9.22 vs 8.92 cycles/MAC), so it stays pin_only. */
#include <stdint.h>
#ifndef MB_INTEGER_HELPERS
#define MB_INTEGER_HELPERS
static inline int64_t mbi_ld(const void *p, int bits, long i) {
    if (bits == 8) return ((const int8_t *)p)[i];
    if (bits == 15 || bits == 16) return ((const int16_t *)p)[i];
    if (bits == 32) return ((const int32_t *)p)[i];
    return ((const int64_t *)p)[i];
}
static inline int64_t mbi_sat(int64_t v, int bits) {
    if (bits >= 64) return v;
    int64_t hi = bits == 15 ? 16383 : (((int64_t)1 << (bits - 1)) - 1);
    int64_t lo = bits == 15 ? -16384 : -((int64_t)1 << (bits - 1));
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline void mbi_st(void *p, int bits, long i, int64_t v) {
    if (bits == 8) ((int8_t *)p)[i] = (int8_t)v;
    else if (bits == 15 || bits == 16) ((int16_t *)p)[i] = (int16_t)v;
    else if (bits == 32) ((int32_t *)p)[i] = (int32_t)v;
    else ((int64_t *)p)[i] = v;
}
static inline int64_t mbi_requant(int64_t t, int32_t M, int32_t s) {
    if (s < 0) t = t * ((int64_t)1 << (-s));
    __int128 p = (__int128)t * (__int128)M + ((__int128)1 << 30);
    int64_t q = (int64_t)(p >> 31);
    if (s > 0) q = (q + ((int64_t)1 << (s - 1))) >> s;
    return q;
}
#endif

#if defined(__riscv)
/* rs1 = the biased weight (the iterated multiplier operand), rs2 = the input code */
#define RQ_MUL(wb, v) ({ int32_t r_; __asm__("mulw %0, %1, %2" : "=r"(r_) : "r"(wb), "r"(v)); r_; })
#else
#define RQ_MUL(wb, v) ((wb) * (v))
#endif
#define RQ_CHUNK 128
#define RQ_TILE(T, MT)                                                                                    \
    do {                                                                                                  \
        const T *x0 = (const T *)input + (long)m0 * K, *x1 = x0 + (MT > 1 ? K : 0);                       \
        const T *x2 = x0 + (MT > 2 ? 2L * K : 0), *x3 = x0 + (MT > 3 ? 3L * K : 0);                       \
        for (int k0 = 0; k0 < K; k0 += RQ_CHUNK) {                                                        \
            int k1 = k0 + RQ_CHUNK < K ? k0 + RQ_CHUNK : K;                                               \
            int32_t p00 = 0, p01 = 0, p10 = 0, p11 = 0, p20 = 0, p21 = 0, p30 = 0, p31 = 0;               \
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;                                                       \
            for (int k = k0; k < k1; k++) {                                                               \
                int32_t a = (int32_t)w0[k] + 128, b = (int32_t)w1[k] + 128, v;                            \
                v = x0[k]; p00 += RQ_MUL(a, v); p01 += RQ_MUL(b, v); s0 += v;                             \
                if (MT > 1) { v = x1[k]; p10 += RQ_MUL(a, v); p11 += RQ_MUL(b, v); s1 += v; }             \
                if (MT > 2) { v = x2[k]; p20 += RQ_MUL(a, v); p21 += RQ_MUL(b, v); s2 += v; }             \
                if (MT > 3) { v = x3[k]; p30 += RQ_MUL(a, v); p31 += RQ_MUL(b, v); s3 += v; }             \
            }                                                                                             \
            acc[0][0] += p00 - 128 * s0; acc[0][1] += p01 - 128 * s0;                                     \
            acc[1][0] += p10 - 128 * s1; acc[1][1] += p11 - 128 * s1;                                     \
            acc[2][0] += p20 - 128 * s2; acc[2][1] += p21 - 128 * s2;                                     \
            acc[3][0] += p30 - 128 * s3; acc[3][1] += p31 - 128 * s3;                                     \
        }                                                                                                 \
    } while (0)
#define RQ_ROWS(T)                                                                                        \
    switch (mt) {                                                                                         \
        case 4: RQ_TILE(T, 4); break;                                                                     \
        case 3: RQ_TILE(T, 3); break;                                                                     \
        case 2: RQ_TILE(T, 2); break;                                                                     \
        default: RQ_TILE(T, 1); break;                                                                    \
    }

void kernel_linear_q(const void *input, int in_bits, const int8_t *weight, const int32_t *bias,
                     void *output, int out_bits, int M, int K, int N, const int32_t *mult, const int32_t *shift,
                     int relu) {
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mt = M - m0 < 4 ? M - m0 : 4;
        for (int n0 = 0; n0 < N; n0 += 2) {
            int nt = N - n0 < 2 ? N - n0 : 2;
            int64_t acc[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            const int8_t *w0 = weight + (long)n0 * K, *w1 = nt > 1 ? w0 + K : w0;
            if (in_bits == 8) {
                RQ_ROWS(int8_t)
            } else if (in_bits == 15 || in_bits == 16) {
                RQ_ROWS(int16_t)
            } else {
                for (int i = 0; i < mt; i++)
                    for (int j = 0; j < nt; j++)
                        for (int k = 0; k < K; k++)
                            acc[i][j] += mbi_ld(input, in_bits, (long)(m0 + i) * K + k) * (int64_t)(j ? w1 : w0)[k];
            }
            for (int i = 0; i < mt; i++)
                for (int j = 0; j < nt; j++) {
                    int n = n0 + j;
                    int64_t a = acc[i][j] + (bias ? bias[n] : 0);
                    if (out_bits < 64) {
                        a = mbi_sat(mbi_requant(a, mult[n], shift[n]), out_bits);
                        if (relu && a < 0) a = 0;
                    }
                    mbi_st(output, out_bits, (long)(m0 + i) * N + n, a);
                }
        }
    }
}
