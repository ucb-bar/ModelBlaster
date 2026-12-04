/* source: curated */
/* algorithm: rvv_int_exact */
/* accuracy_class: bit_exact */
/* origin: add_s8 on the INTEGER vector datapath, bit-exact against the fp32
 *   reference (A25). Same fixed-point formulation as the integer
 *   kernels/rvv/rvv_add_s8_rvv_frm_rmm.c (which is numeric_drift), plus a guard
 *   that makes it exact.
 *
 *   Reference: out = clamp(roundf(RN(RN(a*sa) + RN(b*sb)) / so)), every
 *   operation one fp32 rounding (RN = round to nearest even).
 *
 *   Fast path, per element, int32 only:
 *     acc = a*ma + b*mb, with ma = round(sa/so * 2^S), mb = round(sb/so * 2^S)
 *     (computed once per call in double), S chosen so |ma|,|mb| < 2^23, so
 *     acc never overflows int32. v = acc / 2^S approximates the exact real
 *     x = (a*sa + b*sb)/so with |v - x| <= E_int = 128*(|ma - 2^S sa/so| +
 *     |mb - 2^S sb/so|) / 2^S, and the reference's float result q satisfies
 *     |q - x| <= E_fp = 128*(sa+sb)/so * ((1+2^-24)^3 - 1) (three relative
 *     roundings, products and quotient normal for the guarded scale range).
 *   If v is further than M/2^S >= E_int + E_fp from the nearest half-integer,
 *   q and v round to the same integer (neither can be a tie), so
 *   round_half_away(v) == roundf(q): out = round_half_away(acc / 2^S).
 *   Guard: lanes with |frac(acc/2^S) - 1/2| <= M/2^S are flagged (vcpop). A
 *   chunk with any flagged lane is recomputed on the reference's own fp32
 *   chain (vfmul, vfmul, vfadd, vfdiv under RNE, vfcvt with static RMM =
 *   roundf), which is exact by construction. With typical scales M/2^S is
 *   ~3e-5, so a few chunks in ten thousand take the float path.
 *   Scales outside [2^-60, 2^60], or a ratio too large for a useful S, take
 *   the float path for the whole call.
 *
 *   Gate: tests/test_rvv_f16_a25_kernels.py (every (a, b) int8 pair x the
 *   A21 IR scales, random scales and tie-heavy scales such as sb = so/2).
 *   Identical copies: kernels/rvv_x60/rvv_x60_add_s8_rvv_int_exact.c,
 *   kernels/rvv_f16/rvv_f16_add_s8_rvv_int_exact.c,
 *   kernels/rvv/rvv_add_s8_rvv_int_exact.c. */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

static inline vint32m4_t mb_add_s8_fp32_chain(vint16m2_t va16, vint16m2_t vb16,
                                              float sa, float sb, float so,
                                              size_t vl) {
    vfloat32m4_t fa = __riscv_vfwcvt_f_x_v_f32m4(va16, vl);
    vfloat32m4_t fb = __riscv_vfwcvt_f_x_v_f32m4(vb16, vl);
    fa = __riscv_vfmul_vf_f32m4(fa, sa, vl);
    fb = __riscv_vfmul_vf_f32m4(fb, sb, vl);
    vfloat32m4_t s = __riscv_vfadd_vv_f32m4(fa, fb, vl);
    s = __riscv_vfdiv_vf_f32m4(s, so, vl);
    return __riscv_vfcvt_x_f_v_i32m4_rm(s, __RISCV_FRM_RMM, vl);
}

void kernel_add_s8(const int8_t *a, const int8_t *b, int8_t *output, int n,
                   float scale_a, float scale_b, float scale_out,
                   int activation_min, int activation_max) {
    if (n <= 0) return;
    const int32_t lo = activation_min < -128 ? -128 : (activation_min > 127 ? 127 : activation_min);
    const int32_t hi = activation_max < -128 ? -128 : (activation_max > 127 ? 127 : activation_max);

    /* Per-call fixed-point setup and error bound (double: exact enough that
     * its own rounding is covered by the +2 slack in M). */
    int use_int = 0, S = 0;
    int32_t ma = 0, mb = 0, rnd = 0;
    uint32_t mask = 0, lo_band = 0, band = 0;
    const double sa = scale_a, sb = scale_b, so = scale_out;
    const double LO = 0x1p-60, HI = 0x1p60;
    if (sa >= LO && sa <= HI && sb >= LO && sb <= HI && so >= LO && so <= HI) {
        const double ra = sa / so, rb = sb / so;
        const double mx = ra > rb ? ra : rb;
        S = 24;
        while (S > 0 && mx * ldexp(1.0, S) >= 8388608.0 /* 2^23 */) S--;
        if (S >= 12) {
            const double fa_ = ra * ldexp(1.0, S), fb_ = rb * ldexp(1.0, S);
            ma = (int32_t)llround(fa_);
            mb = (int32_t)llround(fb_);
            const double e_int = 128.0 * (fabs((double)ma - fa_) + fabs((double)mb - fb_));
            const double e_fp = 128.0 * (ra + rb) * 3.0000002 * 0x1p-24 * ldexp(1.0, S);
            const double M = ceil(e_int + e_fp) + 2.0;
            if (M < ldexp(1.0, S - 3)) {
                use_int = 1;
                mask = (uint32_t)((1u << S) - 1u);
                rnd = (int32_t)(1u << (S - 1));
                /* flagged iff (frac - (half - M)) as uint32 <= 2M */
                lo_band = (uint32_t)rnd - (uint32_t)M;
                band = 2u * (uint32_t)M;
            }
        }
    }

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
        vint32m4_t res;
        if (use_int) {
            vint32m4_t va = __riscv_vsext_vf2_i32m4(va16, vl32);
            vint32m4_t vb = __riscv_vsext_vf2_i32m4(vb16, vl32);
            vint32m4_t acc = __riscv_vmul_vx_i32m4(va, ma, vl32);
            acc = __riscv_vmacc_vx_i32m4(acc, mb, vb, vl32);
            vuint32m4_t frac = __riscv_vand_vx_u32m4(
                __riscv_vreinterpret_v_i32m4_u32m4(acc), mask, vl32);
            vbool8_t near = __riscv_vmsleu_vx_u32m4_b8(
                __riscv_vsub_vx_u32m4(frac, lo_band, vl32), band, vl32);
            if (__riscv_vcpop_m_b8(near, vl32) != 0) {
                res = mb_add_s8_fp32_chain(va16, vb16, scale_a, scale_b, scale_out, vl32);
            } else {
                /* round half away from zero: sign * ((|acc| + 2^(S-1)) >> S) */
                vint32m4_t sign = __riscv_vsra_vx_i32m4(acc, 31, vl32);
                vint32m4_t absv = __riscv_vsub_vv_i32m4(
                    __riscv_vxor_vv_i32m4(acc, sign, vl32), sign, vl32);
                vint32m4_t r = __riscv_vsra_vx_i32m4(
                    __riscv_vadd_vx_i32m4(absv, rnd, vl32), (size_t)S, vl32);
                res = __riscv_vsub_vv_i32m4(__riscv_vxor_vv_i32m4(r, sign, vl32), sign, vl32);
            }
        } else {
            res = mb_add_s8_fp32_chain(va16, vb16, scale_a, scale_b, scale_out, vl32);
        }
        res = __riscv_vmax_vx_i32m4(res, lo, vl32);
        res = __riscv_vmin_vx_i32m4(res, hi, vl32);
        vint16m2_t r16 = __riscv_vncvt_x_x_w_i16m2(res, vl16);
        vint8m1_t r8 = __riscv_vncvt_x_x_w_i8m1(r16, vl8);
        __riscv_vse8_v_i8m1(output + i, r8, vl8);
    }
}
