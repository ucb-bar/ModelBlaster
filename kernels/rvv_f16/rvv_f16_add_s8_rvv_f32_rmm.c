/* source: curated */
/* algorithm: rvv_f32_rmm */
/* accuracy_class: bit_exact */
/* origin: the add_s8 reference expression on the vector unit, bit-exact (A25).
 *
 *   Reference (and golden simulator):
 *     fa = (float)a[i] * scale_a;  fb = (float)b[i] * scale_b;
 *     out = clamp((int32_t)roundf((fa + fb) / scale_out), act_min, act_max)
 *   Issued here as the same four separately rounded fp32 operations under the
 *   default RNE mode -- vfwcvt.f.x (exact), vfmul.vf, vfmul.vf, vfadd.vv,
 *   vfdiv.vf -- and roundf as vfcvt.x.f with the static rounding mode RMM
 *   (round to nearest, ties to max magnitude, i.e. ties away from zero). The
 *   _rm intrinsic makes the compiler save frm, set RMM for that one
 *   conversion and restore it, so the arithmetic before it stays RNE. No
 *   vfmacc (it would drop the rounding of a*scale_a) and no reciprocal
 *   multiply (it would change the rounding of the divide).
 *
 *   WHY A NEW ALGORITHM. kernels/rvv/rvv_add_s8_rvv_frm_rmm.c was this design
 *   once (the spec's rvv_frm_rmm entry still describes it), but the file now
 *   holds an integer Q(S) fixed-point rescale written for cores without a
 *   scalar F unit. That version is numeric_drift: on the K1 it moved one
 *   element of yolov8_nano_sf's add_5 by 1 LSB, which grew to max_abs_err=8 at
 *   the output (yolov8_nano_sf int8-pc and the yolov8 mixed builds fail the
 *   on-board golden check). It is left in place for the integer-only cores.
 *   This kernel is installed only in the backend-own directories of the two
 *   backends that need it, both of which have F and Zve32f:
 *     kernels/rvv_f16/rvv_f16_add_s8_rvv_f32_rmm.c   (FireSim Saturn, rvv_f16)
 *     kernels/rvv_x60/rvv_x60_add_s8_rvv_f32_rmm.c   (K1 X60, rvv_x60)
 *   (identical files; tests/test_rvv_f16_a25_kernels.py checks that). A
 *   backend's own directory is probed before its curated aliases, and
 *   rvv_f32_rmm is listed before rvv_frm_rmm, so these two backends pick it
 *   while rvv, rvv_k3* and the integer-only cores keep what they had.
 *
 *   Note on the scalar reference: GCC (-ffp-contract=fast, its default)
 *   compiles the reference's `fa + fb` into fmadd.s, which is NOT the
 *   golden's arithmetic; this kernel follows the golden (no contraction).
 *
 *   One vsetvl per element width from the same element count; e8m1 / e16m2 /
 *   e32m4 share SEW/LMUL, so the vl values are equal (see
 *   rvv_cat2_c1_s8_direct.c for the GCC 14.3 AVL-chaining miscompile this
 *   avoids). */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

void kernel_add_s8(const int8_t *a, const int8_t *b, int8_t *output, int n,
                   float scale_a, float scale_b, float scale_out,
                   int activation_min, int activation_max) {
    int i = 0;
    size_t vl;
    for (; i < n; i += (int)vl) {
        const size_t n_elem = (size_t)(n - i);
        vl = __riscv_vsetvl_e8m1(n_elem);
        size_t vl8 = vl;
        size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
        size_t vl32 = __riscv_vsetvl_e32m4(n_elem);
        vint8m1_t va8 = __riscv_vle8_v_i8m1(a + i, vl8);
        vint8m1_t vb8 = __riscv_vle8_v_i8m1(b + i, vl8);
        vint16m2_t va16 = __riscv_vsext_vf2_i16m2(va8, vl16);
        vint16m2_t vb16 = __riscv_vsext_vf2_i16m2(vb8, vl16);
        vfloat32m4_t fa = __riscv_vfwcvt_f_x_v_f32m4(va16, vl32);
        vfloat32m4_t fb = __riscv_vfwcvt_f_x_v_f32m4(vb16, vl32);
        fa = __riscv_vfmul_vf_f32m4(fa, scale_a, vl32);
        fb = __riscv_vfmul_vf_f32m4(fb, scale_b, vl32);
        vfloat32m4_t s = __riscv_vfadd_vv_f32m4(fa, fb, vl32);
        s = __riscv_vfdiv_vf_f32m4(s, scale_out, vl32);
        vint32m4_t q = __riscv_vfcvt_x_f_v_i32m4_rm(s, __RISCV_FRM_RMM, vl32);
        q = __riscv_vmax_vx_i32m4(q, activation_min, vl32);
        q = __riscv_vmin_vx_i32m4(q, activation_max, vl32);
        vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(q, vl16);
        vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl8);
        __riscv_vse8_v_i8m1(output + i, q8, vl8);
    }
}
