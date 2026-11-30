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
 *   reference's multiply-then-add. Dilation supported. Any shape, any VLEN.
 *
 *   PER-SHAPE SELECTION (K1 board A/B, 2026-11-30, mixed fastdepth + yolov8 se/sf/sh at w1;
 *   /scratch2/dima/vsros_sweep/k1/results/spot_code_f16ow_perop.csv). ow_vec re-reads the input
 *   planes once per 4-output-channel group, which loses to oc_blocked on large planes with many
 *   input channels (1x1 IC64->32 at 224^2: 95.9 ms oc_blocked vs 212.4 ms ow_vec), and on 3x3
 *   convs with 32..80 input channels (80->80 at 12^2: 3.8 vs 7.3 ms); it wins 1.5-8x on deep
 *   small-plane 1x1s and on 3x3s with >= 128 or <= 16 (stride 1) input channels. kernels.c holds
 *   one conv2d_f16 implementation per model, so the choice is made here, per call:
 *     1x1/s1/p0: oc_blocked if OH*OW >= 3136 && OH*OW*IC >= 250000 && OC >= 8, else ow_vec;
 *     otherwise: ow_vec if IC >= 128 || (IC <= 16 && SH == 1 && SW == 1), else oc_blocked.
 *   The rule is fitted to those measurements (every A/B shape lands on its faster kernel).
 *   Both kernels sum in the reference's (ic, kh, kw) order, so either choice is bit-exact.
 *   oc_blocked is the file kernels/rvv_f16/rvv_f16_conv2d_f16_oc_blocked.c, embedded below. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#ifndef MB_CF16_OCT
#define MB_CF16_OCT 4
#endif

/* ---- embedded oc_blocked (kernels/rvv_f16/rvv_f16_conv2d_f16_oc_blocked.c, kernel renamed) ---- */

/* A25 restructure. The taps are summed in the reference's order (ic, then kh,
 * then kw); a plain ic-outermost loop nest cost 2-3.5x in instructions
 * (GCC spilled the four accumulators across the deeper nest). So, per output
 * tile, the in-bounds (kh, kw) taps are listed ONCE -- input offset, weight
 * offset and a per-pixel validity mask -- and the hot loop is a flat
 *   for ic: for tap in list: one strided weight load, up to 4 vfwmacc
 * which keeps the accumulators in registers and visits taps in exactly the
 * reference order. Out-of-bounds taps are skipped (the reference skips them
 * too). TILE is 4 output pixels, then 2, then 1 for the row remainder. */

#ifndef MB_CONV_F16_MAX_TAPS
#define MB_CONV_F16_MAX_TAPS 256
#endif

static inline void mb_ob_store_pixel(_Float16 *output,
                                      ptrdiff_t out_oc_stride_bytes,
                                      size_t out_pix_elems,
                                      vfloat32m4_t vacc, size_t vl)
{
    vfloat16m2_t vout = __riscv_vfncvt_f_f_w_f16m2(vacc, vl);
    __riscv_vsse16_v_f16m2(output + out_pix_elems, out_oc_stride_bytes,
                           vout, vl);
}

/* Tap list for output pixels ow .. ow+T-1 of row oh. Returns the count. */
static inline int mb_ob_taps(int oh, int ow, int T, int IH, int IW,
                              int KH, int KW, int SH, int SW, int PH, int PW,
                              int DH, int DW, int *t_in, int *t_w,
                              unsigned char *t_m)
{
    int nt = 0;
    for (int kh = 0; kh < KH; kh++) {
        const int ih = oh * SH - PH + kh * DH;
        if (ih < 0 || ih >= IH) continue;
        for (int kw = 0; kw < KW; kw++) {
            const int iw0 = ow * SW - PW + kw * DW;
            unsigned m = 0;
            for (int p = 0; p < T; p++) {
                const int iw = iw0 + p * SW;
                if (iw >= 0 && iw < IW) m |= 1u << p;
            }
            if (!m) continue;
            t_in[nt] = ih * IW + iw0;      /* may be < row start; only valid lanes read */
            t_w[nt] = kh * KW + kw;
            t_m[nt] = (unsigned char)m;
            nt++;
        }
    }
    return nt;
}

static void mb_cf16_oc_blocked(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int N, int IC, int IH, int IW, int OC,
                       int KH, int KW, int SH, int SW, int PH, int PW,
                       int DH, int DW)
{
    const int OH = (IH + 2*PH - DH*(KH-1) - 1) / SH + 1;
    const int OW = (IW + 2*PW - DW*(KW-1) - 1) / SW + 1;
    const int KK = KH * KW;
    const ptrdiff_t w_oc_stride_bytes = (ptrdiff_t)IC * KK * sizeof(_Float16);
    const ptrdiff_t out_oc_stride_bytes = (ptrdiff_t)OH * OW * sizeof(_Float16);
    const size_t in_plane = (size_t)IH * IW;

    if (KK > MB_CONV_F16_MAX_TAPS) {
        /* Not reached by any model here; the reference computation. */
        for (int n = 0; n < N; n++)
        for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
            float acc = bias ? (float)bias[oc] : 0.0f;
            for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++) {
                int ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) continue;
                for (int kw = 0; kw < KW; kw++) {
                    int iw = ow * SW - PW + kw * DW;
                    if (iw < 0 || iw >= IW) continue;
                    float v = (float)input[((size_t)(n * IC + ic) * IH + ih) * IW + iw];
                    float w = (float)weight[((size_t)(oc * IC + ic) * KH + kh) * KW + kw];
                    float pr = v * w;   /* exact: fp16 x fp16 fits fp32 */
                    acc += pr;
                }
            }
            output[((size_t)(n * OC + oc) * OH + oh) * OW + ow] = (_Float16)acc;
        }
        return;
    }

    /* OC cache blocking, as before: a TILE_OC slab of weights stays in L1D
     * across the spatial sweep. */
    enum { L1D_OC_BUDGET_BYTES = 24 * 1024 };
    const int vlmax_oc = (int)__riscv_vsetvlmax_e32m4();
    const int oc_slab_bytes = (int)w_oc_stride_bytes;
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

    int t_in[MB_CONV_F16_MAX_TAPS], t_w[MB_CONV_F16_MAX_TAPS];
    unsigned char t_m[MB_CONV_F16_MAX_TAPS];

    for (int oc_outer = 0; oc_outer < OC; oc_outer += TILE_OC) {
        int oc_end = oc_outer + TILE_OC;
        if (oc_end > OC) oc_end = OC;
        for (int n = 0; n < N; n++) {
            const _Float16 *in_n = input + (size_t)n * IC * in_plane;
            for (int oh = 0; oh < OH; oh++) {
                int ow = 0;
                /* ---- 4-pixel tiles ---- */
                for (; ow + 4 <= OW; ow += 4) {
                    const int nt = mb_ob_taps(oh, ow, 4, IH, IW, KH, KW, SH, SW,
                                               PH, PW, DH, DW, t_in, t_w, t_m);
                    for (int oc_base = oc_outer; oc_base < oc_end; ) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));
                        vfloat32m4_t a0, a1, a2, a3;
                        if (bias != NULL) {
                            a0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + oc_base, vl), vl);
                        } else {
                            a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                        }
                        a1 = a0; a2 = a0; a3 = a0;
                        const _Float16 *w_oc = weight + (size_t)oc_base * IC * KK;
                        if (nt == 1 && t_m[0] == 0xFu) {
                            /* One tap (1x1 conv, or a single in-bounds tap):
                             * the order is just ic, so a tight pointer-
                             * stepping loop. */
                            const _Float16 *r = in_n + t_in[0];
                            const _Float16 *wp = w_oc + t_w[0];
                            for (int ic = 0; ic < IC; ic++) {
                                vfloat16m2_t vw = __riscv_vlse16_v_f16m2(wp, w_oc_stride_bytes, vl);
                                a0 = __riscv_vfwmacc_vf_f32m4(a0, r[0], vw, vl);
                                a1 = __riscv_vfwmacc_vf_f32m4(a1, r[SW], vw, vl);
                                a2 = __riscv_vfwmacc_vf_f32m4(a2, r[2 * SW], vw, vl);
                                a3 = __riscv_vfwmacc_vf_f32m4(a3, r[3 * SW], vw, vl);
                                r += in_plane;
                                wp += KK;
                            }
                        } else
                        for (int ic = 0; ic < IC; ic++) {
                            const _Float16 *in_c = in_n + (size_t)ic * in_plane;
                            const _Float16 *w_c = w_oc + (size_t)ic * KK;
                            for (int t = 0; t < nt; t++) {
                                vfloat16m2_t vw = __riscv_vlse16_v_f16m2(w_c + t_w[t], w_oc_stride_bytes, vl);
                                const _Float16 *r = in_c + t_in[t];
                                const unsigned m = t_m[t];
                                if (m == 0xFu) {
                                    a0 = __riscv_vfwmacc_vf_f32m4(a0, r[0], vw, vl);
                                    a1 = __riscv_vfwmacc_vf_f32m4(a1, r[SW], vw, vl);
                                    a2 = __riscv_vfwmacc_vf_f32m4(a2, r[2 * SW], vw, vl);
                                    a3 = __riscv_vfwmacc_vf_f32m4(a3, r[3 * SW], vw, vl);
                                } else {
                                    if (m & 1u) a0 = __riscv_vfwmacc_vf_f32m4(a0, r[0], vw, vl);
                                    if (m & 2u) a1 = __riscv_vfwmacc_vf_f32m4(a1, r[SW], vw, vl);
                                    if (m & 4u) a2 = __riscv_vfwmacc_vf_f32m4(a2, r[2 * SW], vw, vl);
                                    if (m & 8u) a3 = __riscv_vfwmacc_vf_f32m4(a3, r[3 * SW], vw, vl);
                                }
                            }
                        }
                        const size_t ob = ((size_t)n * OC + oc_base) * OH * OW + (size_t)oh * OW + ow;
                        mb_ob_store_pixel(output, out_oc_stride_bytes, ob + 0, a0, vl);
                        mb_ob_store_pixel(output, out_oc_stride_bytes, ob + 1, a1, vl);
                        mb_ob_store_pixel(output, out_oc_stride_bytes, ob + 2, a2, vl);
                        mb_ob_store_pixel(output, out_oc_stride_bytes, ob + 3, a3, vl);
                        oc_base += (int)vl;
                    }
                }
                /* ---- 1-pixel remainder ---- */
                for (; ow < OW; ow++) {
                    const int nt = mb_ob_taps(oh, ow, 1, IH, IW, KH, KW, SH, SW,
                                               PH, PW, DH, DW, t_in, t_w, t_m);
                    for (int oc_base = oc_outer; oc_base < oc_end; ) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));
                        vfloat32m4_t a0;
                        if (bias != NULL) {
                            a0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + oc_base, vl), vl);
                        } else {
                            a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                        }
                        const _Float16 *w_oc = weight + (size_t)oc_base * IC * KK;
                        if (nt == 1) {
                            const _Float16 *r = in_n + t_in[0];
                            const _Float16 *wp = w_oc + t_w[0];
                            for (int ic = 0; ic < IC; ic++) {
                                vfloat16m2_t vw = __riscv_vlse16_v_f16m2(wp, w_oc_stride_bytes, vl);
                                a0 = __riscv_vfwmacc_vf_f32m4(a0, r[0], vw, vl);
                                r += in_plane;
                                wp += KK;
                            }
                        } else
                        for (int ic = 0; ic < IC; ic++) {
                            const _Float16 *in_c = in_n + (size_t)ic * in_plane;
                            const _Float16 *w_c = w_oc + (size_t)ic * KK;
                            for (int t = 0; t < nt; t++) {
                                vfloat16m2_t vw = __riscv_vlse16_v_f16m2(w_c + t_w[t], w_oc_stride_bytes, vl);
                                a0 = __riscv_vfwmacc_vf_f32m4(a0, in_c[t_in[t]], vw, vl);
                            }
                        }
                        const size_t ob = ((size_t)n * OC + oc_base) * OH * OW + (size_t)oh * OW + ow;
                        mb_ob_store_pixel(output, out_oc_stride_bytes, ob, a0, vl);
                        oc_base += (int)vl;
                    }
                }
            }
        }
    }
}

/* ---- end of embedded oc_blocked ---- */

#ifndef MB_CF16_L1W
#define MB_CF16_L1W 16384   /* bytes of weights per output-channel group (flat 1x1 path) */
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
    {
        const long plane = (long)OH * OW;
        const int is_flat = (KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0);
#ifdef MB_CF16_FLAT_OB_RULE
        const int use_ob = is_flat
            ? (plane >= 3136 && plane * IC >= 250000 && OC >= 8)
            : !(IC >= 128 || (IC <= 16 && SH == 1 && SW == 1));
#else
        /* 1x1/s1/p0 always takes the cache-blocked flat path below (input chunk reused
         * across an L1-sized output-channel group); see the header. */
        (void)plane;
        const int use_ob = is_flat ? 0 : !(IC >= 128 || (IC <= 16 && SH == 1 && SW == 1));
#endif
        if (use_ob) {
            mb_cf16_oc_blocked(input, weight, bias, output, N, IC, IH, IW, OC,
                               KH, KW, SH, SW, PH, PW, DH, DW);
            return;
        }
    }
    const int KK = KH * KW;
    const size_t in_plane = (size_t)IH * IW, out_plane = (size_t)OH * OW;
    const ptrdiff_t sstride = (ptrdiff_t)SW * (ptrdiff_t)sizeof(_Float16);
    const size_t wstr = (size_t)IC * KK;          /* weight stride between output channels */
    const int flat = (KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0);

    /* per-tile tap list (general path) */
    ptrdiff_t t_in[MB_CF16_MAXT];
    int t_w[MB_CF16_MAXT], t_lo[MB_CF16_MAXT], t_hi[MB_CF16_MAXT];
    unsigned char t_full[MB_CF16_MAXT];

    if (flat) {
        /* 1x1 / s1 / p0, cache-blocked: output channels in groups whose weights fit
         * MB_CF16_L1W bytes; per group, the pixel chunk loop is outside the 4-OC tile loop, so
         * the chunk's IC input vectors are read from DRAM once per group and then hit cache
         * for the group's other tiles (the plain order re-streamed every input plane once per
         * 4-OC tile: 0.3-0.45x oc_blocked on FastDepth's large-plane 1x1s). Per output the
         * accumulation is still ic = 0..IC-1 in order: bit-exact. */
        int G = (int)(MB_CF16_L1W / ((size_t)IC * sizeof(_Float16)));
        G = (G / MB_CF16_OCT) * MB_CF16_OCT;
        if (G < MB_CF16_OCT) G = MB_CF16_OCT;
        for (int n = 0; n < N; n++) {
            const _Float16 *in_n = input + (size_t)n * IC * in_plane;
            _Float16 *out_n = output + (size_t)n * OC * out_plane;
            for (int g0 = 0; g0 < OC; g0 += G) {
                const int g1 = (g0 + G < OC) ? g0 + G : OC;
                size_t vl;
                for (size_t p0 = 0; p0 < out_plane; p0 += vl) {
                    const size_t n_elem = out_plane - p0;
                    vl = __riscv_vsetvl_e32m4(n_elem);
                    size_t vlh = __riscv_vsetvl_e16m2(n_elem);
                    for (int oc0 = g0; oc0 < g1; oc0 += MB_CF16_OCT) {
                        const int noc = (g1 - oc0) < MB_CF16_OCT ? (g1 - oc0) : MB_CF16_OCT;
                        const _Float16 *w0 = weight + (size_t)oc0 * wstr;
                        vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(bias ? (float)bias[oc0] : 0.0f, vl);
                        vfloat32m4_t a1 = __riscv_vfmv_v_f_f32m4((bias && noc > 1) ? (float)bias[oc0 + 1] : 0.0f, vl);
                        vfloat32m4_t a2 = __riscv_vfmv_v_f_f32m4((bias && noc > 2) ? (float)bias[oc0 + 2] : 0.0f, vl);
                        vfloat32m4_t a3 = __riscv_vfmv_v_f_f32m4((bias && noc > 3) ? (float)bias[oc0 + 3] : 0.0f, vl);
                        const _Float16 *xp = in_n + p0;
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
                            const _Float16 *wp = w0;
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
                }
            }
        }
        return;
    }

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
