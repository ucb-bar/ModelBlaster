/* source: curated */
/* algorithm: ow_vec */
/* accuracy_class: bit_exact */
/* origin: conv2d_f16, NCHW, OIHW weights, vectorised over OUTPUT PIXELS (K1 fp16 task).
 *   The oc_blocked kernel vectorises over output channels, so every tap is a strided weight gather
 *   (stride IC*KH*KW elements) and every output pixel a strided scatter (stride OH*OW) -- 0.55
 *   GMAC/s on the X60 for FastDepth's 1280->512 1x1 at 14x14.
 *
 *   Here one vector is a run of output pixels of one output channel group: for a 1x1 / stride 1 /
 *   pad 0 conv the whole OH*OW plane is contiguous and is processed as one flat row; otherwise one
 *   output row at a time. MB_CF16_OCT output channels share each input load: per tap (ic, kh, kw)
 *   one unit-stride (or short-stride) input load and MB_CF16_OCT vfwmacc.vf with scalar weights.
 *   Edge taps use a lane mask, masked loads and mask-undisturbed vfwmacc (= the reference's
 *   `continue`). Accumulators: fp32 in registers, one rounding to fp16 at the (unit-stride) store.
 *
 *   Bit-exact: per output pixel the accumulator starts at the bias and adds the taps in the
 *   reference's (ic, kh, kw) order; fp16 x fp16 products are exact in fp32, so vfwmacc equals the
 *   reference's multiply-then-add. Dilation supported. Any shape, any VLEN. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#ifndef MB_CF16_OCT
#define MB_CF16_OCT 4
#endif

#define MB_CF16_MAXT 64   /* taps per output row tile kept in the list (KH*KW <= 64; else generic) */

/* 4-output-channel accumulate of one input vector x (fp16, vl lanes) with weights wt[j*wstr]. */
#define MB_CF16_ACC4(X, WT, WSTR)                                                     \
    do {                                                                              \
        a0 = __riscv_vfwmacc_vf_f32m4(a0, (WT)[0], (X), vl);                          \
        if (noc > 1) a1 = __riscv_vfwmacc_vf_f32m4(a1, (WT)[(WSTR)], (X), vl);        \
        if (noc > 2) a2 = __riscv_vfwmacc_vf_f32m4(a2, (WT)[2 * (WSTR)], (X), vl);    \
        if (noc > 3) a3 = __riscv_vfwmacc_vf_f32m4(a3, (WT)[3 * (WSTR)], (X), vl);    \
    } while (0)
#define MB_CF16_ACC4_M(M, X, WT, WSTR)                                                     \
    do {                                                                                   \
        a0 = __riscv_vfwmacc_vf_f32m4_mu((M), a0, (WT)[0], (X), vl);                       \
        if (noc > 1) a1 = __riscv_vfwmacc_vf_f32m4_mu((M), a1, (WT)[(WSTR)], (X), vl);     \
        if (noc > 2) a2 = __riscv_vfwmacc_vf_f32m4_mu((M), a2, (WT)[2 * (WSTR)], (X), vl); \
        if (noc > 3) a3 = __riscv_vfwmacc_vf_f32m4_mu((M), a3, (WT)[3 * (WSTR)], (X), vl); \
    } while (0)

void kernel_conv2d_f16(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int N, int IC, int IH, int IW, int OC,
                       int KH, int KW, int SH, int SW, int PH, int PW,
                       int DH, int DW)
{
    const int OH = (IH + 2 * PH - DH * (KH - 1) - 1) / SH + 1;
    const int OW = (IW + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
    if (OH <= 0 || OW <= 0) return;
    const int KK = KH * KW;
    const size_t in_plane = (size_t)IH * IW, out_plane = (size_t)OH * OW;
    const ptrdiff_t sstride = (ptrdiff_t)SW * (ptrdiff_t)sizeof(_Float16);
    const size_t wstr = (size_t)IC * KK;          /* weight stride between output channels */
    const int flat = (KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0);

    /* per-tile tap list (general path) */
    ptrdiff_t t_in[MB_CF16_MAXT];
    int t_w[MB_CF16_MAXT], t_lo[MB_CF16_MAXT], t_hi[MB_CF16_MAXT];
    unsigned char t_full[MB_CF16_MAXT];

    for (int n = 0; n < N; n++) {
        const _Float16 *in_n = input + (size_t)n * IC * in_plane;
        _Float16 *out_n = output + (size_t)n * OC * out_plane;
        for (int oc0 = 0; oc0 < OC; oc0 += MB_CF16_OCT) {
            const int noc = (OC - oc0) < MB_CF16_OCT ? (OC - oc0) : MB_CF16_OCT;
            const _Float16 *w0 = weight + (size_t)oc0 * wstr;
            const float b0 = bias ? (float)bias[oc0] : 0.0f;
            const float b1 = (bias && noc > 1) ? (float)bias[oc0 + 1] : 0.0f;
            const float b2 = (bias && noc > 2) ? (float)bias[oc0 + 2] : 0.0f;
            const float b3 = (bias && noc > 3) ? (float)bias[oc0 + 3] : 0.0f;

            if (flat) {
                /* 1x1 / s1 / p0: output pixel p = input pixel p, plane is one contiguous row */
                size_t vl;
                for (size_t p0 = 0; p0 < out_plane; p0 += vl) {
                    const size_t n_elem = out_plane - p0;
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    size_t vlh = __riscv_vsetvl_e16m2(n_elem);
                    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b0, vl);
                    vfloat32m4_t a1 = __riscv_vfmv_v_f_f32m4(b1, vl);
                    vfloat32m4_t a2 = __riscv_vfmv_v_f_f32m4(b2, vl);
                    vfloat32m4_t a3 = __riscv_vfmv_v_f_f32m4(b3, vl);
                    const _Float16 *xp = in_n + p0;
                    const _Float16 *wp = w0;
                    if (noc == 4) {
                        const _Float16 *q0 = w0, *q1 = w0 + wstr, *q2 = w0 + 2 * wstr, *q3 = w0 + 3 * wstr;
                        const _Float16 *const qe = w0 + IC;
                        while (q0 < qe) {
                            vfloat16m2_t x = __riscv_vle16_v_f16m2(xp, vlh);
                            a0 = __riscv_vfwmacc_vf_f32m4(a0, *q0++, x, vl);
                            a1 = __riscv_vfwmacc_vf_f32m4(a1, *q1++, x, vl);
                            a2 = __riscv_vfwmacc_vf_f32m4(a2, *q2++, x, vl);
                            a3 = __riscv_vfwmacc_vf_f32m4(a3, *q3++, x, vl);
                            xp += in_plane;
                        }
                    } else {
                        for (int ic = 0; ic < IC; ic++) {
                            vfloat16m2_t x = __riscv_vle16_v_f16m2(xp, vlh);
                            MB_CF16_ACC4(x, wp, wstr);
                            xp += in_plane; wp++;
                        }
                    }
                    _Float16 *op = out_n + (size_t)oc0 * out_plane + p0;
                    __riscv_vse16_v_f16m2(op, __riscv_vfncvt_f_f_w_f16m2(a0, vlh), vlh);
                    if (noc > 1) __riscv_vse16_v_f16m2(op + out_plane, __riscv_vfncvt_f_f_w_f16m2(a1, vlh), vlh);
                    if (noc > 2) __riscv_vse16_v_f16m2(op + 2 * out_plane, __riscv_vfncvt_f_f_w_f16m2(a2, vlh), vlh);
                    if (noc > 3) __riscv_vse16_v_f16m2(op + 3 * out_plane, __riscv_vfncvt_f_f_w_f16m2(a3, vlh), vlh);
                }
                continue;
            }

            for (int oh = 0; oh < OH; oh++) {
                size_t vl;
                for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
                    const size_t n_elem = (size_t)(OW - ow0);
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    size_t vlh = __riscv_vsetvl_e16m2(n_elem);
                    const int last = ow0 + (int)vl - 1;
                    /* taps of this tile, in (kh, kw) order */
                    int nt = 0;
                    for (int kh = 0; kh < KH && KK <= MB_CF16_MAXT; kh++) {
                        const int ih = oh * SH - PH + kh * DH;
                        if (ih < 0 || ih >= IH) continue;
                        for (int kw = 0; kw < KW; kw++) {
                            const int off = kw * DW - PW;
                            int lo = (off >= 0) ? 0 : (-off + SW - 1) / SW;
                            int hi = (IW - 1 - off < 0) ? -1 : (IW - 1 - off) / SW;
                            if (lo < ow0) lo = ow0;
                            if (hi > last) hi = last;
                            if (lo > hi) continue;
                            t_in[nt] = (ptrdiff_t)ih * IW + (ptrdiff_t)ow0 * SW + off;
                            t_w[nt] = kh * KW + kw;
                            t_lo[nt] = lo - ow0; t_hi[nt] = hi - ow0;
                            t_full[nt] = (lo == ow0 && hi == last);
                            nt++;
                        }
                    }
                    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b0, vl);
                    vfloat32m4_t a1 = __riscv_vfmv_v_f_f32m4(b1, vl);
                    vfloat32m4_t a2 = __riscv_vfmv_v_f_f32m4(b2, vl);
                    vfloat32m4_t a3 = __riscv_vfmv_v_f_f32m4(b3, vl);
                    vuint32m4_t lane = __riscv_vid_v_u32m4(vl);
                    for (int ic = 0; ic < IC; ic++) {
                        const _Float16 *in_c = in_n + (size_t)ic * in_plane;
                        const _Float16 *wic = w0 + (size_t)ic * KK;
                        for (int t = 0; t < nt; t++) {
                            const _Float16 *base = in_c + t_in[t];
                            const _Float16 *wt = wic + t_w[t];
                            if (t_full[t]) {
                                vfloat16m2_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m2(base, vlh)
                                    : __riscv_vlse16_v_f16m2(base, sstride, vlh);
                                MB_CF16_ACC4(x, wt, wstr);
                            } else {
                                vbool8_t m = __riscv_vmand_mm_b8(
                                    __riscv_vmsgeu_vx_u32m4_b8(lane, (uint32_t)t_lo[t], vl),
                                    __riscv_vmsleu_vx_u32m4_b8(lane, (uint32_t)t_hi[t], vl), vl);
                                vfloat16m2_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m2_m(m, base, vlh)
                                    : __riscv_vlse16_v_f16m2_m(m, base, sstride, vlh);
                                MB_CF16_ACC4_M(m, x, wt, wstr);
                            }
                        }
                    }
                    if (KK > MB_CF16_MAXT) {
                        /* not reached by any model here: scalar reference for this tile */
                        for (int j = 0; j < noc; j++)
                            for (int ow = ow0; ow <= last; ow++) {
                                float acc = bias ? (float)bias[oc0 + j] : 0.0f;
                                for (int ic = 0; ic < IC; ic++)
                                    for (int kh = 0; kh < KH; kh++) {
                                        int ih = oh * SH - PH + kh * DH;
                                        if (ih < 0 || ih >= IH) continue;
                                        for (int kw = 0; kw < KW; kw++) {
                                            int iw = ow * SW - PW + kw * DW;
                                            if (iw < 0 || iw >= IW) continue;
                                            float pr = (float)in_n[(size_t)ic * in_plane + (size_t)ih * IW + iw]
                                                     * (float)w0[(size_t)j * wstr + (size_t)ic * KK + kh * KW + kw];
                                            acc += pr;
                                        }
                                    }
                                out_n[(size_t)(oc0 + j) * out_plane + (size_t)oh * OW + ow] = (_Float16)acc;
                            }
                        continue;
                    }
                    _Float16 *op = out_n + (size_t)oc0 * out_plane + (size_t)oh * OW + ow0;
                    __riscv_vse16_v_f16m2(op, __riscv_vfncvt_f_f_w_f16m2(a0, vlh), vlh);
                    if (noc > 1) __riscv_vse16_v_f16m2(op + out_plane, __riscv_vfncvt_f_f_w_f16m2(a1, vlh), vlh);
                    if (noc > 2) __riscv_vse16_v_f16m2(op + 2 * out_plane, __riscv_vfncvt_f_f_w_f16m2(a2, vlh), vlh);
                    if (noc > 3) __riscv_vse16_v_f16m2(op + 3 * out_plane, __riscv_vfncvt_f_f_w_f16m2(a3, vlh), vlh);
                }
            }
        }
    }
}
#undef MB_CF16_ACC4
#undef MB_CF16_ACC4_M
