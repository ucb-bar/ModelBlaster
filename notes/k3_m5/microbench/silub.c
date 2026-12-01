/* silub: per-element cost of the binary16 silu on the A100 / X100 (k3_m5): S1 the fp32 fast form (kern_f16.c
 * silu_fast_vec) at e32m4, S2 the same at e32m8 (vl 2x), S3 a 65536-entry binary16 table with vluxei32 gathers,
 * S4 the table with two masked vluxei16 gathers (|x| index, sign tables), S5 scalar table lookups.
 * Input: N binary16 values drawn from a conv-output-like distribution (normal, sd 2) in an L1-sized buffer. */
#define _GNU_SOURCE
#include <math.h>
#include <riscv_vector.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mb_placement.h"
typedef _Float16 h16;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
#define VEXP(M, T)                                                                                                     \
static inline vfloat32##M##_t vexp_##M(vfloat32##M##_t x, size_t vl) {                                                 \
    x = __riscv_vfmin_vf_f32##M(__riscv_vfmax_vf_f32##M(x, -87.3f, vl), 88.3f, vl);                                    \
    vfloat32##M##_t t = __riscv_vfmul_vf_f32##M(x, 1.44269504088896341f, vl);                                          \
    vint32##M##_t n = __riscv_vfcvt_x_f_v_i32##M(t, vl);                                                               \
    vfloat32##M##_t nf = __riscv_vfcvt_f_x_v_f32##M(n, vl);                                                            \
    vfloat32##M##_t r = __riscv_vfnmsac_vf_f32##M(x, 0.693359375f, nf, vl);                                            \
    r = __riscv_vfnmsac_vf_f32##M(r, -2.12194440e-4f, nf, vl);                                                         \
    vfloat32##M##_t p = __riscv_vfmv_v_f_f32##M(1.9875691500e-4f, vl);                                                 \
    p = __riscv_vfmadd_vv_f32##M(p, r, __riscv_vfmv_v_f_f32##M(1.3981999507e-3f, vl), vl);                             \
    p = __riscv_vfmadd_vv_f32##M(p, r, __riscv_vfmv_v_f_f32##M(8.3334519073e-3f, vl), vl);                             \
    p = __riscv_vfmadd_vv_f32##M(p, r, __riscv_vfmv_v_f_f32##M(4.1665795894e-2f, vl), vl);                             \
    p = __riscv_vfmadd_vv_f32##M(p, r, __riscv_vfmv_v_f_f32##M(1.6666665459e-1f, vl), vl);                             \
    p = __riscv_vfmadd_vv_f32##M(p, r, __riscv_vfmv_v_f_f32##M(5.0000001201e-1f, vl), vl);                             \
    vfloat32##M##_t r2 = __riscv_vfmul_vv_f32##M(r, r, vl);                                                            \
    p = __riscv_vfmadd_vv_f32##M(p, r2, __riscv_vfadd_vf_f32##M(r, 1.0f, vl), vl);                                     \
    vint32##M##_t e = __riscv_vsll_vx_i32##M(__riscv_vadd_vx_i32##M(n, 127, vl), 23, vl);                              \
    return __riscv_vfmul_vv_f32##M(p, __riscv_vreinterpret_v_i32##M##_f32##M(e), vl);                                  \
}                                                                                                                      \
static inline vfloat32##M##_t silu_##M(vfloat32##M##_t x, size_t vl) {                                                 \
    const vfloat32##M##_t d = __riscv_vfadd_vf_f32##M(vexp_##M(__riscv_vfneg_v_f32##M(x, vl), vl), 1.0f, vl);          \
    const vfloat32##M##_t two = __riscv_vfmv_v_f_f32##M(2.0f, vl);                                                     \
    vfloat32##M##_t r = __riscv_vfrec7_v_f32##M(d, vl);                                                                \
    r = __riscv_vfmul_vv_f32##M(r, __riscv_vfnmsac_vv_f32##M(two, d, r, vl), vl);                                      \
    r = __riscv_vfmul_vv_f32##M(r, __riscv_vfnmsac_vv_f32##M(two, d, r, vl), vl);                                      \
    vfloat32##M##_t q = __riscv_vfmul_vv_f32##M(x, r, vl);                                                             \
    const vfloat32##M##_t e = __riscv_vfnmsac_vv_f32##M(x, q, d, vl);                                                  \
    q = __riscv_vfmacc_vv_f32##M(q, e, r, vl);                                                                         \
    q = __riscv_vfsgnj_vv_f32##M(q, x, vl);                                                                            \
    return __riscv_vmerge_vvm_f32##M(q, x, __riscv_vmfeq_vf_f32##M##_b##T(__riscv_vfabs_v_f32##M(x, vl), INFINITY, vl), vl); \
}
VEXP(m4, 8)
VEXP(m8, 4)
int main(int argc, char **argv)
{
    int cpu = atoi(argv[1]); const int N = argc > 2 ? atoi(argv[2]) : 8192;
    if (mb_place_current_thread(cpu)) { printf("place failed\n"); return 1; }
    h16 *x = aligned_alloc(64, N * 2), *y = aligned_alloc(64, N * 2), *y1 = aligned_alloc(64, N * 2);
    uint16_t *tab = aligned_alloc(64, 65536 * 2), *in = aligned_alloc(64, 65536 * 2);
    srand(1);
    for (int i = 0; i < N; i++) { double u1 = (rand() + 1.0) / (RAND_MAX + 2.0), u2 = rand() / (RAND_MAX + 1.0);
        x[i] = (h16)(2.0 * sqrt(-2 * log(u1)) * cos(6.2831853 * u2)); }
    for (int i = 0; i < 65536; i++) in[i] = (uint16_t)i;
    for (int i = 0; i < 65536;) { size_t vl = __riscv_vsetvl_e32m4(65536 - i);
        __riscv_vse16_v_f16m2((h16 *)tab + i, __riscv_vfncvt_f_f_w_f16m2(silu_m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2((h16 *)in + i, vl), vl), vl), vl), vl); i += vl; }
    const int reps = 50;
    for (int S = 1; S <= 5; S++) {
        double best = 1e30;
        for (int r = 0; r < reps; r++) {
            double t0 = now();
            if (S == 1) for (int i = 0; i < N;) { size_t vl = __riscv_vsetvl_e32m4(N - i);
                __riscv_vse16_v_f16m2(y + i, __riscv_vfncvt_f_f_w_f16m2(silu_m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x + i, vl), vl), vl), vl), vl); i += vl; }
            else if (S == 2) for (int i = 0; i < N;) { size_t vl = __riscv_vsetvl_e32m8(N - i);
                __riscv_vse16_v_f16m4(y + i, __riscv_vfncvt_f_f_w_f16m4(silu_m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(x + i, vl), vl), vl), vl), vl); i += vl; }
            else if (S == 3) for (int i = 0; i < N;) { size_t vl = __riscv_vsetvl_e16m4(N - i);
                vuint32m8_t o = __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4((const uint16_t *)x + i, vl), vl), 1, vl);
                __riscv_vse16_v_u16m4((uint16_t *)y + i, __riscv_vluxei32_v_u16m4(tab, o, vl), vl); i += vl; }
            else if (S == 4) for (int i = 0; i < N;) { size_t vl = __riscv_vsetvl_e16m4(N - i);
                vuint16m4_t h = __riscv_vle16_v_u16m4((const uint16_t *)x + i, vl);
                vbool4_t neg = __riscv_vmsgeu_vx_u16m4_b4(h, 0x8000, vl);
                vuint16m4_t o = __riscv_vsll_vx_u16m4(__riscv_vand_vx_u16m4(h, 0x7fff, vl), 1, vl);
                vuint16m4_t a = __riscv_vluxei16_v_u16m4(tab, o, vl);
                a = __riscv_vluxei16_v_u16m4_mu(neg, a, tab + 32768, o, vl);
                __riscv_vse16_v_u16m4((uint16_t *)y + i, a, vl); i += vl; }
            else { const uint16_t *a = (const uint16_t *)x; uint16_t *o = (uint16_t *)y;
                for (int i = 0; i < N; i += 4) { const uint16_t a0 = a[i], a1 = a[i + 1], a2 = a[i + 2], a3 = a[i + 3];
                    o[i] = tab[a0]; o[i + 1] = tab[a1]; o[i + 2] = tab[a2]; o[i + 3] = tab[a3]; } }
            double dt = now() - t0; if (dt < best) best = dt;
        }
        if (S == 1) memcpy(y1, y, N * 2);
        printf("SILUB cpu %d N %d S%d ns_per_elem %.3f same_as_S1 %d\n", cpu, N, S, best / N, !memcmp(y, y1, N * 2));
    }
    return 0;
}
