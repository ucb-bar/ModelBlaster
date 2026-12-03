#include <riscv_vector.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef _Float16 h16;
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

static inline vfloat32m4_t ld16(const h16 *p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl); }
static inline void st16(h16 *p, vfloat32m4_t v, size_t vl) { __riscv_vse16_v_f16m2(p, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl); }
static vfloat32m4_t exact(vfloat32m4_t x, size_t vl) { return __riscv_vfdiv_vv_f32m4(x, __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl), vl); }
static vfloat32m4_t fast(vfloat32m4_t x, size_t vl, int nr, int corr)
{
    const vfloat32m4_t d = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl);
    const vfloat32m4_t two = __riscv_vfmv_v_f_f32m4(2.0f, vl);
    vfloat32m4_t r = __riscv_vfrec7_v_f32m4(d, vl);
    for (int k = 0; k < nr; k++) r = __riscv_vfmul_vv_f32m4(r, __riscv_vfnmsac_vv_f32m4(two, d, r, vl), vl);
    vfloat32m4_t q = __riscv_vfmul_vv_f32m4(x, r, vl);
    for (int k = 0; k < corr; k++) { const vfloat32m4_t e = __riscv_vfnmsac_vv_f32m4(x, q, d, vl); q = __riscv_vfmacc_vv_f32m4(q, e, r, vl); }
    q = __riscv_vfsgnj_vv_f32m4(q, x, vl);                                              /* silu keeps x's sign (-0) */
    return __riscv_vmerge_vvm_f32m4(q, x, __riscv_vmfeq_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, vl), INFINITY, vl), vl);   /* +-inf */
}
int main(void)
{
    static uint16_t in[65536], a[65536], b[65536]; static float fa[65536], fb[65536];
    for (int i = 0; i < 65536; i++) in[i] = (uint16_t)i;
    for (int i = 0; i < 65536;) { size_t vl = __riscv_vsetvl_e32m4(65536 - i); vfloat32m4_t x = ld16((h16 *)in + i, vl);
        vfloat32m4_t e = exact(x, vl); st16((h16 *)a + i, e, vl); __riscv_vse32_v_f32m4(fa + i, e, vl); i += (int)vl; }
    int cfg[][2] = {{1, 1}, {0, 2}, {1, 2}, {0, 3}};
    for (int c = 0; c < 4; c++) {
        int bad = 0, bad32 = 0, shown = 0;
        for (int i = 0; i < 65536;) { size_t vl = __riscv_vsetvl_e32m4(65536 - i); vfloat32m4_t x = ld16((h16 *)in + i, vl);
            vfloat32m4_t f = fast(x, vl, cfg[c][0], cfg[c][1]); st16((h16 *)b + i, f, vl); __riscv_vse32_v_f32m4(fb + i, f, vl); i += (int)vl; }
        for (int i = 0; i < 65536; i++) {
            bad32 += memcmp(&fa[i], &fb[i], 4) != 0;
            if (a[i] != b[i]) { bad++; if (shown < 6) { h16 xi; memcpy(&xi, &in[i], 2); printf("  x=%a (0x%04x) exact32=%a fast32=%a\n", (double)(float)xi, i, (double)fa[i], (double)fb[i]); shown++; } }
        }
        printf("newton %d corr %d: f16 mismatches %d, f32 mismatches %d\n", cfg[c][0], cfg[c][1], bad, bad32);
    }
    return 0;
}
