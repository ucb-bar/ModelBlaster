/* source: curated */
/* algorithm: rvv_vsmul_vnclip_pc */
/* accuracy_class: bit_exact */
/* weight_layout: ihwoc */
/* origin: rvv_x60 (SpaceMiT K1) version of kernels/rvv/rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c, found first by the
 *   rvv_x60 alias-major probe, so FireSim / K3 builds keep the rvv original (k1_kernels round, 2026-12-01).
 *
 *   Why: the rvv kernel vectorises over output channels (vl = OC block) and feeds every vwmacc one input byte through
 *   a scalar load + add, 4 output pixels per weight vector. On the K1 X60 it ran yolov8_nano's 63 convs at 3.2 GMAC/s
 *   per hart (86 ms at one hart, k1a27 profile), and a conv with 16 or 32 output channels gains nothing from OC
 *   shards (the vector just gets shorter): the stem and the 80x80 / 40x40 layers took the same time at widths 1,
 *   2 and 4.
 *
 *   Here the vectors run over output pixels: symmetric int8 (input and filter offsets 0, every K1 cell conv) is
 *   copied once per call into zero-padded int16 planes, one per (row phase, column phase, input channel):
 *   plane[kh%SH][kw%SW][ic][R][Wq], padded row r*SH + rp, padded column c*SW + cp, Wq = OW + (KW-1)/SW. Output
 *   pixel (oh, ow) sits at flat index q = oh*Wq + ow and its tap (kh, kw) at q + (kh/SH)*Wq + kw/SW of its plane,
 *   so every tap is a unit-stride vector load over 32 consecutive q, for both strides. Six output channels share
 *   each input vector (six vwmacc.vx with the IHWOC weight bytes as scalars). Columns ow >= OW of the flat grid are
 *   computed and dropped. 1x1 stride-1 unpadded convs read the input directly (q = pixel index).
 *
 *   Numerics: the int32 accumulator is bias + the exact sum of int8 products, the same in any order; the requantize
 *   is the rvv kernel's per lane: vsmul RNU by the channel's multiplier, vsll by max(-shift, 0), vnclip RNU by
 *   max(shift, 0) to int16 (shift amounts read from their low 5 bits, as the per-lane vector forms do), saturating
 *   + output_offset, clamp, narrow. Byte-identical. Non-zero offsets, stride > 2, scratch allocation failure: the
 *   rvv kernel's code (copied below, renamed). */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>

static void mb_x60pc_rvv_ref(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output,
                             int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
                             int input_offset, int filter_offset, int output_offset,
                             const int32_t *output_multiplier, const int32_t *output_shift,
                             int activation_min, int activation_max);

static void *mb_x60pc_scratch(int slot, size_t n)
{
    static _Thread_local void *buf[2];
    static _Thread_local size_t cap[2];
    if (n > cap[slot]) {
        free(buf[slot]);
        size_t c = (n + 4095) & ~(size_t)4095;
        buf[slot] = aligned_alloc(64, c);
        cap[slot] = buf[slot] ? c : 0;
        if (!buf[slot]) return 0;
    }
    return buf[slot];
}

static inline vint8m1_t mb_x60pc_rq(vint32m4_t acc, int32_t mult, int32_t shift, int ooff, int amin, int amax, size_t vl)
{
    const uint32_t lsh = (uint32_t)(-shift > 0 ? -shift : 0), rsh = (uint32_t)(shift > 0 ? shift : 0);
    vint32m4_t s = __riscv_vsmul_vx_i32m4(acc, mult, __RISCV_VXRM_RNU, vl);
    s = __riscv_vsll_vx_i32m4(s, (size_t)(lsh & 31), vl);
    vint16m2_t o = __riscv_vnclip_wx_i16m2(s, (size_t)(rsh & 31), __RISCV_VXRM_RNU, vl);
    o = __riscv_vsadd_vx_i16m2(o, (int16_t)ooff, vl);
    o = __riscv_vmax_vx_i16m2(o, (int16_t)amin, vl);
    o = __riscv_vmin_vx_i16m2(o, (int16_t)amax, vl);
    return __riscv_vnsra_wx_i8m1(o, 0, vl);
}

/* 6 output channels (c[0..5], duplicates allowed for a short block; stored only for j < nst) over flat pixels
 * [q0, q0 + vl): taps from int16 planes (P16) or the raw int8 input (P8, 1x1 direct). */
#define MB_X60PC_BODY(LOADX)                                                                                     \
    vint32m4_t a0 = __riscv_vmv_v_x_i32m4(bias ? bias[c0] : 0, vl), a1 = __riscv_vmv_v_x_i32m4(bias ? bias[c1] : 0, vl); \
    vint32m4_t a2 = __riscv_vmv_v_x_i32m4(bias ? bias[c2] : 0, vl), a3 = __riscv_vmv_v_x_i32m4(bias ? bias[c3] : 0, vl); \
    vint32m4_t a4 = __riscv_vmv_v_x_i32m4(bias ? bias[c4] : 0, vl), a5 = __riscv_vmv_v_x_i32m4(bias ? bias[c5] : 0, vl); \
    for (int t = 0; t < T; t++) {                                                                               \
        vint16m2_t x = LOADX;                                                                                   \
        const int8_t *wt = weight + (size_t)t * OC;                                                             \
        a0 = __riscv_vwmacc_vx_i32m4(a0, (int16_t)wt[c0], x, vl);                                               \
        a1 = __riscv_vwmacc_vx_i32m4(a1, (int16_t)wt[c1], x, vl);                                               \
        a2 = __riscv_vwmacc_vx_i32m4(a2, (int16_t)wt[c2], x, vl);                                               \
        a3 = __riscv_vwmacc_vx_i32m4(a3, (int16_t)wt[c3], x, vl);                                               \
        a4 = __riscv_vwmacc_vx_i32m4(a4, (int16_t)wt[c4], x, vl);                                               \
        a5 = __riscv_vwmacc_vx_i32m4(a5, (int16_t)wt[c5], x, vl);                                               \
    }                                                                                                           \
    __riscv_vse8_v_i8m1(dst + (size_t)0 * dstr, mb_x60pc_rq(a0, mult[c0], shift[c0], ooff, amin, amax, vl), vl); \
    if (nst > 1) __riscv_vse8_v_i8m1(dst + (size_t)1 * dstr, mb_x60pc_rq(a1, mult[c1], shift[c1], ooff, amin, amax, vl), vl); \
    if (nst > 2) __riscv_vse8_v_i8m1(dst + (size_t)2 * dstr, mb_x60pc_rq(a2, mult[c2], shift[c2], ooff, amin, amax, vl), vl); \
    if (nst > 3) __riscv_vse8_v_i8m1(dst + (size_t)3 * dstr, mb_x60pc_rq(a3, mult[c3], shift[c3], ooff, amin, amax, vl), vl); \
    if (nst > 4) __riscv_vse8_v_i8m1(dst + (size_t)4 * dstr, mb_x60pc_rq(a4, mult[c4], shift[c4], ooff, amin, amax, vl), vl); \
    if (nst > 5) __riscv_vse8_v_i8m1(dst + (size_t)5 * dstr, mb_x60pc_rq(a5, mult[c5], shift[c5], ooff, amin, amax, vl), vl);

/* planes: tap t = (ic*KH + kh)*KW + kw reads planes16 + toff[t] + q0 */
static __attribute__((noinline)) void mb_x60pc_blk16(const int16_t *planes16, const int64_t *toff, int T,
        const int8_t *weight, const int32_t *bias, const int32_t *mult, const int32_t *shift, int OC,
        int c0, int c1, int c2, int c3, int c4, int c5, int nst, size_t q0, size_t vl,
        int8_t *dst, size_t dstr, int ooff, int amin, int amax)
{
    MB_X60PC_BODY(__riscv_vle16_v_i16m2(planes16 + toff[t] + q0, vl))
}

/* 1x1 / stride 1 / no padding: tap t = ic reads input + t*P + q0 (int8, widened here) */
static __attribute__((noinline)) void mb_x60pc_blk8(const int8_t *in, size_t P, int T,
        const int8_t *weight, const int32_t *bias, const int32_t *mult, const int32_t *shift, int OC,
        int c0, int c1, int c2, int c3, int c4, int c5, int nst, size_t q0, size_t vl,
        int8_t *dst, size_t dstr, int ooff, int amin, int amax)
{
    MB_X60PC_BODY(__riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(in + (size_t)t * P + q0, vl), vl))
}

void kernel_conv2d_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier, const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    if (input_offset != 0 || filter_offset != 0 || N < 1 || IC < 1 || OC < 1 || OH < 1 || OW < 1 ||
        SH < 1 || SH > 2 || SW < 1 || SW > 2 || PH < 0 || PW < 0) {
        mb_x60pc_rvv_ref(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                         input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                         activation_min, activation_max);
        return;
    }
    /* Shape rule from the K1 board bench (k1_kernels kbench_conv, yolov8_nano's 63 convs, harts 0 and 4): the
     * pixel-vectorised path wins on every 1x1, on 3x3 stride 1 down to 10x10 outputs and on the small-IC stride-2
     * stem; the rvv kernel's OC-vectorised code wins on 3x3 stride 1 at 5x5 (short pixel vectors) and on stride-2
     * layers with IC >= 8 and more than 5x5 outputs. Both are byte-identical; this only picks the faster one. */
    {
        const int pix = (KH == 1 && KW == 1 && SH == 1 && SW == 1) ? 1
                      : (SH == 1 && SW == 1) ? (OH * OW >= 64)
                      : (IC < 8 || OH * OW <= 25);
        if (!pix) {
            mb_x60pc_rvv_ref(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                             input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                             activation_min, activation_max);
            return;
        }
    }
    const int *mult = output_multiplier, *shift = output_shift;
    const int ooff = output_offset, amin = activation_min, amax = activation_max;
    const size_t M = (size_t)OH * OW;
    const int direct = (KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0);
    const int T = IC * KH * KW;
    const size_t VLM = __riscv_vsetvlmax_e32m4();
    if (direct) {
        for (int n = 0; n < N; n++) {
            const int8_t *in = input + (size_t)n * IC * M;
            int8_t *out = output + (size_t)n * OC * M;
            size_t vl;
            for (size_t q0 = 0; q0 < M; q0 += vl) {
                vl = __riscv_vsetvl_e32m4(M - q0);
                for (int oc0 = 0; oc0 < OC; oc0 += 6) {
                    const int nb = OC - oc0 < 6 ? OC - oc0 : 6;
#define MB_C(j) (oc0 + ((j) < nb ? (j) : nb - 1))
                    mb_x60pc_blk8(in, M, T, weight, bias, mult, shift, OC, MB_C(0), MB_C(1), MB_C(2), MB_C(3), MB_C(4), MB_C(5), nb,
                                  q0, vl, out + (size_t)oc0 * M + q0, M, ooff, amin, amax);
#undef MB_C
                }
            }
        }
        return;
    }
    const int Wq = OW + (KW - 1) / SW, R = OH + (KH - 1) / SH;
    const size_t PP = (size_t)R * Wq + (size_t)VLM + 8;        /* elements per plane, + read-ahead margin */
    const size_t nplanes = (size_t)SH * SW * IC;
    const size_t Mq = (size_t)OH * Wq;
    int16_t *planes = (int16_t *)mb_x60pc_scratch(0, nplanes * PP * 2 + (size_t)T * 8);
    int8_t *stage = (Wq == OW) ? 0 : (int8_t *)mb_x60pc_scratch(1, (size_t)OC * Mq + 64);
    if (!planes || (Wq != OW && !stage)) {
        mb_x60pc_rvv_ref(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                         input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                         activation_min, activation_max);
        return;
    }
    int64_t *toff = (int64_t *)(planes + nplanes * PP);
    for (int ic = 0; ic < IC; ic++)
        for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++)
                toff[(ic * KH + kh) * KW + kw] = (int64_t)((((size_t)((kh % SH) * SW + (kw % SW)) * IC + ic) * PP)
                                                            + (size_t)(kh / SH) * Wq + (size_t)(kw / SW));
    for (int n = 0; n < N; n++) {
        const int8_t *in = input + (size_t)n * IC * IH * IW;
        int8_t *out = output + (size_t)n * OC * M;
        /* pack: zero planes, then each input row into its (row phase, column phase) planes, widened to int16 */
        memset(planes, 0, nplanes * PP * 2);
        for (int ic = 0; ic < IC; ic++)
            for (int ih = 0; ih < IH; ih++) {
                const int pr = ih + PH, rp = pr % SH, r = pr / SH;
                if (r >= R) continue;
                const int8_t *src = in + ((size_t)ic * IH + ih) * IW;
                for (int cp = 0; cp < SW; cp++) {
                    /* input columns iw with (iw + PW) % SW == cp -> column (iw + PW) / SW */
                    int iw0 = ((cp - PW) % SW + SW) % SW;           /* first iw >= 0 in this phase */
                    int c0 = (iw0 + PW) / SW;
                    int cnt = iw0 < IW ? (IW - 1 - iw0) / SW + 1 : 0;
                    if (c0 + cnt > Wq) cnt = Wq - c0;
                    if (cnt <= 0) continue;
                    int16_t *dst = planes + (((size_t)(rp * SW + cp) * IC + ic) * PP) + (size_t)r * Wq + c0;
                    size_t vl;
                    for (int x = 0; x < cnt; x += (int)vl) {
                        vl = __riscv_vsetvl_e8m2((size_t)(cnt - x));
                        vint8m2_t v = (SW == 1) ? __riscv_vle8_v_i8m2(src + iw0 + x, vl)
                                                : __riscv_vlse8_v_i8m2(src + iw0 + (size_t)x * SW, SW, vl);
                        __riscv_vse16_v_i16m4(dst + x, __riscv_vsext_vf2_i16m4(v, vl), vl);
                    }
                }
            }
        int8_t *dbase = (Wq == OW) ? out : stage;
        const size_t dstr = (Wq == OW) ? M : Mq;
        size_t vl;
        for (size_t q0 = 0; q0 < Mq; q0 += vl) {
            vl = __riscv_vsetvl_e32m4(Mq - q0);
            for (int oc0 = 0; oc0 < OC; oc0 += 6) {
                const int nb = OC - oc0 < 6 ? OC - oc0 : 6;
#define MB_C(j) (oc0 + ((j) < nb ? (j) : nb - 1))
                mb_x60pc_blk16(planes, toff, T, weight, bias, mult, shift, OC, MB_C(0), MB_C(1), MB_C(2), MB_C(3), MB_C(4), MB_C(5), nb,
                               q0, vl, dbase + (size_t)oc0 * dstr + q0, dstr, ooff, amin, amax);
#undef MB_C
            }
        }
        if (Wq != OW)
            for (int oc = 0; oc < OC; oc++)
                for (int oh = 0; oh < OH; oh++) {
                    const int8_t *sr = stage + (size_t)oc * Mq + (size_t)oh * Wq;
                    int8_t *dr = out + (size_t)oc * M + (size_t)oh * OW;
                    size_t v2;
                    for (int x = 0; x < OW; x += (int)v2) {
                        v2 = __riscv_vsetvl_e8m2((size_t)(OW - x));
                        __riscv_vse8_v_i8m2(dr + x, __riscv_vle8_v_i8m2(sr + x, v2), v2);
                    }
                }
    }
}

/* ---- the rvv kernel (kernels/rvv/rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c), renamed: the fallback ---- */
#ifndef MB_CONV_TILE
#define MB_CONV_TILE 4
#endif

/* Per-oc requant vectors for the current OC block (lanes oc_base .. oc_base+vl). */
#define MB_PC_LOAD_REQ()                                                      \
    vint32m4_t _pm = __riscv_vle32_v_i32m4(output_multiplier + oc_base, vl);  \
    vint32m4_t _ps = __riscv_vle32_v_i32m4(output_shift + oc_base, vl);       \
    vuint32m4_t _psl = __riscv_vreinterpret_v_i32m4_u32m4(                    \
        __riscv_vmax_vx_i32m4(__riscv_vneg_v_i32m4(_ps, vl), 0, vl));         \
    vuint16m2_t _psr = __riscv_vncvt_x_x_w_u16m2(                             \
        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmax_vx_i32m4(_ps, 0, vl)), vl)

#define MB_PC_STORE_PIX(ACC, OFF)                                                \
    do {                                                                      \
        vint32m4_t _sc = __riscv_vsmul_vv_i32m4((ACC), _pm, __RISCV_VXRM_RNU, vl); \
        _sc = __riscv_vsll_vv_i32m4(_sc, _psl, vl);                          \
        vint16m2_t _o16 = __riscv_vnclip_wv_i16m2(_sc, _psr, __RISCV_VXRM_RNU, vl); \
        _o16 = __riscv_vsadd_vx_i16m2(_o16, (int16_t)output_offset, vl);      \
        _o16 = __riscv_vmax_vx_i16m2(_o16, (int16_t)activation_min, vl);      \
        _o16 = __riscv_vmin_vx_i16m2(_o16, (int16_t)activation_max, vl);      \
        vint8m1_t _v = __riscv_vnsra_wx_i8m1(_o16, 0, vl);                   \
        __riscv_vsse8_v_i8m1((op) + (OFF), st, _v, vl);                       \
    } while (0)

static void mb_x60pc_rvv_ref(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      const int32_t *output_multiplier, const int32_t *output_shift,
                      int activation_min, int activation_max)
{
    int OH = (IH + 2*PH - KH) / SH + 1;
    int OW = (IW + 2*PW - KW) / SW + 1;

    const ptrdiff_t oc_stride = (ptrdiff_t)IC * KH * KW;

    /* OC cache blocking, lifted from rvv_oc_blocked: keep a TILE_OC slab of
     * weights resident in L1D across the whole spatial sweep instead of
     * walking the entire weight tensor per output position. */
    enum { L1D_OC_BUDGET_BYTES = 24 * 1024 };
    const int vlmax_oc = (int)__riscv_vsetvlmax_e32m4();
    const int oc_slab_bytes = (int)oc_stride;
    int TILE_OC;
    if (oc_slab_bytes > 0 && oc_slab_bytes <= L1D_OC_BUDGET_BYTES) {
        TILE_OC = L1D_OC_BUDGET_BYTES / oc_slab_bytes;
        if (TILE_OC > vlmax_oc) TILE_OC = (TILE_OC / vlmax_oc) * vlmax_oc;
        else                    TILE_OC = vlmax_oc;
    } else {
        TILE_OC = vlmax_oc;
    }
    if (TILE_OC > OC) TILE_OC = OC;
    if (TILE_OC <= 0) TILE_OC = OC;

    for (int oc_outer = 0; oc_outer < OC; oc_outer += TILE_OC) {
        int oc_end = oc_outer + TILE_OC;
        if (oc_end > OC) oc_end = OC;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int ow = 0;

            /* ---- tiled strip: MB_CONV_TILE pixels share each weight load ---- */
            for (; ow + MB_CONV_TILE <= OW; ow += MB_CONV_TILE) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));

                    vint32m4_t a0, a1, a2, a3;
                    if (bias != NULL) {
                        vint32m4_t vb = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                        a0 = vb; a1 = vb; a2 = vb; a3 = vb;
                    } else {
                        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
                        a0 = vz; a1 = vz; a2 = vz; a3 = vz;
                    }

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;

                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            int iw_last = iw0 + (MB_CONV_TILE - 1) * SW + (KW - 1);
                            const int8_t *ip = in_ic + (size_t)ih * IW + iw0;

                            if (row_in && iw0 >= 0 && iw_last < IW) {
                                /* all taps of all TILE pixels in bounds */
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    const int8_t *q = ip + kw;
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)q[0]        + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)q[SW]       + input_offset), vw16, vl);
                                    a2 = __riscv_vwmacc_vx_i32m4(a2,
                                        (int16_t)((int32_t)q[2*SW]     + input_offset), vw16, vl);
                                    a3 = __riscv_vwmacc_vx_i32m4(a3,
                                        (int16_t)((int32_t)q[3*SW]     + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            } else {
                                const int8_t *in_row = in_ic + (size_t)ih * IW;
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    int8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                                    if (row_in) {
                                        int w0 = iw0 + kw;
                                        if (w0 >= 0 && w0 < IW)             b0 = in_row[w0];
                                        if (w0+SW >= 0 && w0+SW < IW)       b1 = in_row[w0+SW];
                                        if (w0+2*SW >= 0 && w0+2*SW < IW)   b2 = in_row[w0+2*SW];
                                        if (w0+3*SW >= 0 && w0+3*SW < IW)   b3 = in_row[w0+3*SW];
                                    }
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)b0 + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)b1 + input_offset), vw16, vl);
                                    a2 = __riscv_vwmacc_vx_i32m4(a2,
                                        (int16_t)((int32_t)b2 + input_offset), vw16, vl);
                                    a3 = __riscv_vwmacc_vx_i32m4(a3,
                                        (int16_t)((int32_t)b3 + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(a0, 0);
                    MB_PC_STORE_PIX(a1, 1);
                    MB_PC_STORE_PIX(a2, 2);
                    MB_PC_STORE_PIX(a3, 3);

                    oc_base += (int)vl;
                }
            }

            /* ---- half-width strip: 2 pixels per weight load.
             * OW=7 shapes (dronet conv_modules.4/5/6) left 3 of every
             * 7 columns on the untiled path, which is why they gained
             * least from TILE=4 (19-33% of the vwmacc ceiling vs ~50%
             * for OW=56/14). A 2-pixel tier reclaims most of it. */
            for (; ow + 2 <= OW; ow += 2) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));

                    vint32m4_t a0, a1;
                    if (bias != NULL) {
                        vint32m4_t vb = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                        a0 = vb; a1 = vb;
                    } else {
                        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
                        a0 = vz; a1 = vz;
                    }

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;

                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            int iw_last = iw0 + 1 * SW + (KW - 1);
                            const int8_t *ip = in_ic + (size_t)ih * IW + iw0;

                            if (row_in && iw0 >= 0 && iw_last < IW) {
                                /* all taps of all TILE pixels in bounds */
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    const int8_t *q = ip + kw;
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)q[0]        + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)q[SW]       + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            } else {
                                const int8_t *in_row = in_ic + (size_t)ih * IW;
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    int8_t b0 = 0, b1 = 0;
                                    if (row_in) {
                                        int w0 = iw0 + kw;
                                        if (w0 >= 0 && w0 < IW)             b0 = in_row[w0];
                                        if (w0+SW >= 0 && w0+SW < IW)       b1 = in_row[w0+SW];
                                    }
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)b0 + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)b1 + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(a0, 0);
                    MB_PC_STORE_PIX(a1, 1);

                    oc_base += (int)vl;
                }
            }

            /* ---- remainder columns: one pixel at a time ---- */
            for (; ow < OW; ow++) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));
                    vint32m4_t vacc;
                    if (bias != NULL) vacc = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                    else              vacc = __riscv_vmv_v_x_i32m4(0, vl);

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;
                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *in_row = in_ic + (size_t)ih * IW;
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            for (int kw = 0; kw < KW; kw++) {
                                int iw = iw0 + kw;
                                int8_t in_byte = 0;
                                if (row_in && iw >= 0 && iw < IW)
                                    in_byte = in_row[iw];
                                vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                    vw8, (int16_t)filter_offset, vl);
                                vacc = __riscv_vwmacc_vx_i32m4(vacc,
                                    (int16_t)((int32_t)in_byte + input_offset),
                                    vw16, vl);
                                wq += OC;
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(vacc, 0);
                    oc_base += (int)vl;
                }
            }
        }
    }
    }
}


#undef MB_PC_STORE_PIX
#undef MB_PC_LOAD_REQ
