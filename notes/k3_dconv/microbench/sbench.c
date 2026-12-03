/* sbench.c (k3_dconv): per-element cost of the fp16 silu of kern_f16.c (hew_vec K_SILU: widen, x / (1 + vexp(-x)),
 * narrow) on L1 data, one core, and of its parts. sbench CPU */
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef _Float16 h16;
int mb_place_current_thread(int cpu);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static inline vfloat32m4_t vexp(vfloat32m4_t x, size_t vl)
{
    x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.3f, vl), 88.3f, vl);
    vfloat32m4_t t = __riscv_vfmul_vf_f32m4(x, 1.44269504088896341f, vl);
    vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(t, vl);
    vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, nf, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(5.0000001201e-1f, vl), vl);
    vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r2, __riscv_vfadd_vf_f32m4(r, 1.0f, vl), vl);
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}
static inline vfloat32m2_t vexp2(vfloat32m2_t x, size_t vl)
{
    x = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(x, -87.3f, vl), 88.3f, vl);
    vfloat32m2_t t = __riscv_vfmul_vf_f32m2(x, 1.44269504088896341f, vl);
    vint32m2_t n = __riscv_vfcvt_x_f_v_i32m2(t, vl);
    vfloat32m2_t nf = __riscv_vfcvt_f_x_v_f32m2(n, vl);
    vfloat32m2_t r = __riscv_vfnmsac_vf_f32m2(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m2(r, -2.12194440e-4f, nf, vl);
    vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(5.0000001201e-1f, vl), vl);
    vfloat32m2_t r2 = __riscv_vfmul_vv_f32m2(r, r, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r2, __riscv_vfadd_vf_f32m2(r, 1.0f, vl), vl);
    vint32m2_t e = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(e), vl);
}
#define NE 4096
static h16 a[NE] __attribute__((aligned(64))), y[NE] __attribute__((aligned(64)));
#define RUN(name, body) do { double t0 = now(); for (int rep = 0; rep < 2000; rep++) for (int i = 0; i < NE;) { \
    size_t vl = __riscv_vsetvl_e32m4(NE - i); vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a + i, vl), vl); body; \
    __riscv_vse16_v_f16m2(y + i, __riscv_vfncvt_f_f_w_f16m2(x, vl), vl); i += (int)vl; } \
    printf("%-26s %.3f ns/elem\n", name, (now() - t0) / 2000 / NE * 1e9); } while (0)
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (mb_place_current_thread(atoi(argv[1]))) return 2;
    for (int i = 0; i < NE; i++) a[i] = (h16)((i % 200 - 100) * 0.05f);
    RUN("ld/st only", (void)0);
    RUN("vexp", x = vexp(x, vl));
    RUN("vfdiv x/(1+x)", x = __riscv_vfdiv_vv_f32m4(x, __riscv_vfadd_vf_f32m4(x, 1.0f, vl), vl));
    RUN("silu (hew_vec)", x = __riscv_vfdiv_vv_f32m4(x, __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl), vl));
    RUN("silu w/o div (mul)", x = __riscv_vfmul_vv_f32m4(x, __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl), vl));
    { size_t vm = __riscv_vsetvlmax_e32m4(); printf("vlmax e32m4 %zu\n", vm); }
    {   /* 2 x m4 interleaved: both denominators, then both divides */
        double t0 = now(); const size_t V = __riscv_vsetvlmax_e32m4();
        for (int rep = 0; rep < 2000; rep++) for (int i = 0; i < NE; i += 2 * (int)V) {
            vfloat32m4_t x0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a + i, V), V), x1 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a + i + V, V), V);
            vfloat32m4_t d0 = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x0, V), V), 1.0f, V);
            vfloat32m4_t d1 = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x1, V), V), 1.0f, V);
            x0 = __riscv_vfdiv_vv_f32m4(x0, d0, V); x1 = __riscv_vfdiv_vv_f32m4(x1, d1, V);
            __riscv_vse16_v_f16m2(y + i, __riscv_vfncvt_f_f_w_f16m2(x0, V), V); __riscv_vse16_v_f16m2(y + i + V, __riscv_vfncvt_f_f_w_f16m2(x1, V), V);
        }
        printf("%-26s %.3f ns/elem\n", "silu 2 x m4 interleaved", (now() - t0) / 2000 / NE * 1e9);
    }
    {   /* 4 x m2 interleaved */
        double t0 = now(); const size_t V = __riscv_vsetvlmax_e32m2();
        for (int rep = 0; rep < 2000; rep++) for (int i = 0; i < NE; i += 4 * (int)V) {
            vfloat32m2_t x0 = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(a + i, V), V), x1 = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(a + i + V, V), V);
            vfloat32m2_t x2 = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(a + i + 2 * V, V), V), x3 = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(a + i + 3 * V, V), V);
            vfloat32m2_t d0 = __riscv_vfadd_vf_f32m2(vexp2(__riscv_vfneg_v_f32m2(x0, V), V), 1.0f, V);
            vfloat32m2_t d1 = __riscv_vfadd_vf_f32m2(vexp2(__riscv_vfneg_v_f32m2(x1, V), V), 1.0f, V);
            vfloat32m2_t d2 = __riscv_vfadd_vf_f32m2(vexp2(__riscv_vfneg_v_f32m2(x2, V), V), 1.0f, V);
            vfloat32m2_t d3 = __riscv_vfadd_vf_f32m2(vexp2(__riscv_vfneg_v_f32m2(x3, V), V), 1.0f, V);
            x0 = __riscv_vfdiv_vv_f32m2(x0, d0, V); x1 = __riscv_vfdiv_vv_f32m2(x1, d1, V); x2 = __riscv_vfdiv_vv_f32m2(x2, d2, V); x3 = __riscv_vfdiv_vv_f32m2(x3, d3, V);
            __riscv_vse16_v_f16m1(y + i, __riscv_vfncvt_f_f_w_f16m1(x0, V), V); __riscv_vse16_v_f16m1(y + i + V, __riscv_vfncvt_f_f_w_f16m1(x1, V), V);
            __riscv_vse16_v_f16m1(y + i + 2 * V, __riscv_vfncvt_f_f_w_f16m1(x2, V), V); __riscv_vse16_v_f16m1(y + i + 3 * V, __riscv_vfncvt_f_f_w_f16m1(x3, V), V);
        }
        printf("%-26s %.3f ns/elem\n", "silu 4 x m2 interleaved", (now() - t0) / 2000 / NE * 1e9);
    }
    {   /* 2 x m4: exp of the next pair overlapped with this pair's divides (software pipeline) */
        double t0 = now(); const size_t V = __riscv_vsetvlmax_e32m4();
        for (int rep = 0; rep < 2000; rep++) {
            vfloat32m4_t x0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a, V), V);
            vfloat32m4_t d0 = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x0, V), V), 1.0f, V);
            for (int i = 0; i < NE; i += (int)V) {
                vfloat32m4_t q = __riscv_vfdiv_vv_f32m4(x0, d0, V);
                if (i + (int)V < NE) { x0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a + i + V, V), V); d0 = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x0, V), V), 1.0f, V); }
                __riscv_vse16_v_f16m2(y + i, __riscv_vfncvt_f_f_w_f16m2(q, V), V);
            }
        }
        printf("%-26s %.3f ns/elem\n", "silu m4 sw-pipelined", (now() - t0) / 2000 / NE * 1e9);
    }
    return 0;
}
