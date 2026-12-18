/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: rvv_x60 (SpaceMiT K1) copy of kernels/rvv/rvv_cat4_c1_s8_direct.c (k1_kernels round, 2026-12-01);
 *   FireSim / K3 builds keep the rvv original. The rvv kernel requantises plane by plane (H*W elements per
 *   vector loop, 25-1600 at the K1 sizes) with three vsetvli per strip; an input's channels are contiguous in
 *   both the input and the output (NCHW, channel concat), so here each input is one flat block. Same chain per
 *   element as the rvv kernel (cat2: saturating narrows then an int8 clamp; cat3 / cat4: an int32 clamp then
 *   truncating narrows; see mb_x60_cat_block): identical output. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#ifndef MB_X60_CAT_BLOCK_DEFINED
#define MB_X60_CAT_BLOCK_DEFINED
/* One input's channel block, contiguous in both tensors: the rvv kernel's per-element chain, unchanged
 * (sext to int32, int -> float, * ratio, float -> int at the dynamic rounding mode, vnclip RDN to int16 and
 * int8, clamp), over the whole block at once instead of plane by plane. ratio == 1 with the full int8 range
 * is a copy: every step of the chain is then exact on int8 values. */
static void mb_x60_cat_block(const int8_t *src, int8_t *dst, size_t n, float ratio, int amin, int amax, int i32clamp)
{
    const int full = i32clamp ? (amin <= -128 && amax >= 127) : ((int8_t)amin == -128 && (int8_t)amax == 127);
    if (ratio == 1.0f && full) {
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e8m8(n - i);
            __riscv_vse8_v_i8m8(dst + i, __riscv_vle8_v_i8m8(src + i, vl), vl);
        }
        return;
    }
    size_t vl;
    if (i32clamp) {   /* cat3 / cat4 chain: sext to int32, float, * ratio, round, clamp in int32, truncate */
        for (size_t i = 0; i < n; i += vl) {
            const size_t n_elem = n - i;
            vl = __riscv_vsetvl_e8m2(n_elem);
            size_t vl32 = __riscv_vsetvl_e32m8(n_elem), vl16 = __riscv_vsetvl_e16m4(n_elem);
            vint32m8_t v32 = __riscv_vsext_vf4_i32m8(__riscv_vle8_v_i8m2(src + i, vl), vl32);
            vfloat32m8_t vf = __riscv_vfmul_vf_f32m8(__riscv_vfcvt_f_x_v_f32m8(v32, vl32), ratio, vl32);
            vint32m8_t vr = __riscv_vfcvt_x_f_v_i32m8(vf, vl32);
            vr = __riscv_vmax_vx_i32m8(vr, amin, vl32);
            vr = __riscv_vmin_vx_i32m8(vr, amax, vl32);
            __riscv_vse8_v_i8m2(dst + i, __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(vr, vl16), vl), vl);
        }
        return;
    }
    for (size_t i = 0; i < n; i += vl) {   /* cat2 chain */
        const size_t n_elem = n - i;
        vl = __riscv_vsetvl_e8m2(n_elem);
        vint8m2_t v8 = __riscv_vle8_v_i8m2(src + i, vl);
        size_t vl16 = __riscv_vsetvl_e16m4(n_elem);
        vint16m4_t v16 = __riscv_vsext_vf2_i16m4(v8, vl16);
        size_t vl32 = __riscv_vsetvl_e32m8(n_elem);
        vint32m8_t v32 = __riscv_vsext_vf2_i32m8(v16, vl32);
        vfloat32m8_t vf = __riscv_vfcvt_f_x_v_f32m8(v32, vl32);
        vf = __riscv_vfmul_vf_f32m8(vf, ratio, vl32);
        vint32m8_t vi = __riscv_vfcvt_x_f_v_i32m8(vf, vl32);
        vl16 = __riscv_vsetvl_e16m4(n_elem);
        vint16m4_t vi16 = __riscv_vnclip_wx_i16m4(vi, 0, __RISCV_VXRM_RDN, vl16);
        size_t vl8 = __riscv_vsetvl_e8m2(n_elem);
        vint8m2_t vi8 = __riscv_vnclip_wx_i8m2(vi16, 0, __RISCV_VXRM_RDN, vl8);
        vi8 = __riscv_vmax_vx_i8m2(vi8, (int8_t)amin, vl8);
        vi8 = __riscv_vmin_vx_i8m2(vi8, (int8_t)amax, vl8);
        __riscv_vse8_v_i8m2(dst + i, vi8, vl8);
    }
}
#endif

void kernel_cat4_c1_s8(const int8_t *in0, int c0, float scale0, const int8_t *in1, int c1, float scale1, const int8_t *in2, int c2, float scale2, const int8_t *in3, int c3, float scale3,
                    int8_t *output,
                    int N, int H, int W,
                    float scale_out,
                    int activation_min, int activation_max) {
    const size_t stride = (size_t)H * W;
    const int8_t *ins[4] = { in0, in1, in2, in3 };
    const int cs[4] = { c0, c1, c2, c3 };
    const float ratios[4] = { scale0 / scale_out, scale1 / scale_out, scale2 / scale_out, scale3 / scale_out };
    const int ctot = c0 + c1 + c2 + c3;
    for (int n = 0; n < N; n++) {
        int out_c = 0;
        for (int i = 0; i < 4; i++) {
            mb_x60_cat_block(ins[i] + (size_t)n * cs[i] * stride, output + ((size_t)n * ctot + out_c) * stride,
                             (size_t)cs[i] * stride, ratios[i], activation_min, activation_max, 1);
            out_c += cs[i];
        }
    }
}
