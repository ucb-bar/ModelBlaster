/* source: curated */
/* algorithm: ow_vec */
/* accuracy_class: bit_exact */
#define MB_CORE_SATURN   /* FireSim Saturn curated copy (fs-kernels): Saturn-tuned paths */
/* origin: depthwise_conv2d_f16, NCHW, vectorised over OUTPUT COLUMNS of one (n, c, oh) (K1 fp16
 *   task). The previous oc_vec kernel vectorised over channels: every tap was two strided gathers
 *   with a stride of one whole input plane (100 KB at 224x224), plus a strided scatter per output
 *   pixel -- about 50 M MAC/s on the X60 (FastDepth-224's 5x5 224x224x64 layer: 1586 ms).
 *
 *   Here one vector is a run of up to VLMAX(e32m8) output columns of one row. The fp32
 *   accumulators stay in registers across the KH*KW taps; each tap is ONE unit-stride (SW = 1) or
 *   short-stride (SW > 1) load of the input row and ONE vfwmacc.vf with the tap's weight. Edge taps
 *   (padding) use a vid-compare lane mask, a masked load (inactive lanes are not accessed) and a
 *   mask-undisturbed vfwmacc, i.e. exactly the reference's `continue` on out-of-bounds taps.
 *
 *   Bit-exact against the reference: per output pixel the fp32 accumulator starts at the bias and
 *   adds the taps in the reference's (kh, kw) order; each product of two fp16 values is exact in
 *   fp32 (22 significant bits), so the fused vfwmacc equals the reference's multiply-then-add; one
 *   rounding to fp16 at the store. Any N, C, IH, IW, K, S, P, VLEN.
 *
 *   Short rows (K1 A/B of 5693dcd1: 7x7 planes ran 0.7x of oc_vec, vl = 7 of 64 lanes):
 *   - packed-rows path (SH = SW = 1, OH = IH, OW = IW, i.e. "same" stride-1 layers, and
 *     2*OW <= VLMAX(e32m8)): one vector holds R = VLMAX / OW whole output rows. For a tap
 *     (kh, kw) the R input row segments are contiguous (row pitch IW = OW), so the tap is
 *     one unit-stride load of R*OW elements; padding columns use a per-kw lane mask
 *     (precomputed once, kept in memory with vsm/vlm) and padding rows a row mask computed
 *     only in the top/bottom chunks. Same per-pixel (kh, kw) order and masked skip.
 *   - otherwise OW < 8 falls back to the channel-vectorised oc_vec kernel (embedded below),
 *     which was faster for those shapes on the K1. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

static void mb_dw_oc_vec(const _Float16 *input, const _Float16 *weight,
                                 const _Float16 *bias, _Float16 *output,
                                 int N, int IC, int IH, int IW, int OC,
                                 int KH, int KW, int SH, int SW,
                                 int PH, int PW)
{
    (void)IC;   /* depthwise: IC == OC by definition; weight has IC=1 dim. */
    const int OH = (IH + 2*PH - KH) / SH + 1;
    const int OW = (IW + 2*PW - KW) / SW + 1;
    const ptrdiff_t in_c_stride_bytes  = (ptrdiff_t)IH * IW * sizeof(_Float16);
    const ptrdiff_t w_c_stride_bytes   = (ptrdiff_t)KH * KW * sizeof(_Float16);
    const ptrdiff_t out_c_stride_bytes = (ptrdiff_t)OH * OW * sizeof(_Float16);

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            for (int ow = 0; ow < OW; ow++) {
                int oc_base = 0;
                while (oc_base < OC) {
                    size_t vl = __riscv_vsetvl_e16m2((size_t)(OC - oc_base));

                    /* Seed the fp32 accumulator with the bias (widened
                     * from fp16) so we don't need a separate add at the
                     * end. NULL bias → zero. */
                    vfloat32m4_t vacc;
                    if (bias != NULL) {
                        vfloat16m2_t vb16 = __riscv_vle16_v_f16m2(
                            bias + oc_base, vl);
                        vacc = __riscv_vfwcvt_f_f_v_f32m4(vb16, vl);
                    } else {
                        vacc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                    }

                    for (int kh = 0; kh < KH; kh++) {
                        int ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        for (int kw = 0; kw < KW; kw++) {
                            int iw = ow * SW - PW + kw;
                            if (iw < 0 || iw >= IW) continue;

                            /* input[n, oc_base..oc_base+vl, ih, iw],
                             * stride IH*IW elements per OC. */
                            const _Float16 *in_p = input
                                + ((size_t)n * OC + oc_base) * IH * IW
                                + (size_t)ih * IW + iw;
                            vfloat16m2_t va = __riscv_vlse16_v_f16m2(
                                in_p, in_c_stride_bytes, vl);

                            /* weight[oc_base..oc_base+vl, 0, kh, kw],
                             * stride KH*KW per OC. (depthwise weight
                             * shape is (OC, 1, KH, KW).) */
                            const _Float16 *w_p = weight
                                + (size_t)oc_base * KH * KW
                                + (size_t)kh * KW + kw;
                            vfloat16m2_t vw = __riscv_vlse16_v_f16m2(
                                w_p, w_c_stride_bytes, vl);

                            vacc = __riscv_vfwmacc_vv_f32m4(vacc, va, vw, vl);
                        }
                    }

                    /* Narrow fp32 → fp16 and store with OC stride. */
                    vfloat16m2_t vout = __riscv_vfncvt_f_f_w_f16m2(vacc, vl);
                    _Float16 *out_p = output
                        + ((size_t)n * OC + oc_base) * OH * OW
                        + (size_t)oh * OW + ow;
                    __riscv_vsse16_v_f16m2(out_p, out_c_stride_bytes, vout, vl);

                    oc_base += (int)vl;
                }
            }
        }
    }
}

#define MB_DW_MAXKW 16
#define MB_DW_MASKB 256   /* bytes per stored mask: VLMAX(e32m8) <= 2048 lanes */

/* Returns 1 when it handled the call. */
static int mb_dw_packed_rows(const _Float16 *input, const _Float16 *weight,
                             const _Float16 *bias, _Float16 *output,
                             int N, int C, int H, int W, int KH, int KW, int PH, int PW)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    if (KW > MB_DW_MAXKW || vlmax > 8 * MB_DW_MASKB || (size_t)W * 2 > vlmax) return 0;
    const int R = (int)(vlmax / (size_t)W);
    const size_t vfull = (size_t)R * (size_t)W;
    uint8_t cmask[MB_DW_MAXKW][MB_DW_MASKB];
    int cfull[MB_DW_MAXKW];
    vuint32m8_t lane = __riscv_vid_v_u32m8(vfull);
    vuint32m8_t rowv = __riscv_vdivu_vx_u32m8(lane, (uint32_t)W, vfull);
    vuint32m8_t colv = __riscv_vremu_vx_u32m8(lane, (uint32_t)W, vfull);
    for (int kw = 0; kw < KW; kw++) {
        /* valid: 0 <= col + kw - PW < W  <=>  PW - kw <= col <= W - 1 + PW - kw */
        const int lo = PW - kw, hi = W - 1 + PW - kw;
        cfull[kw] = (lo <= 0 && hi >= W - 1);
        vbool4_t m;
        if (hi < 0 || lo > W - 1) {
            m = __riscv_vmclr_m_b4(vfull);
            cfull[kw] = -1;               /* tap never valid */
        } else {
            m = __riscv_vmand_mm_b4(
                __riscv_vmsgeu_vx_u32m8_b4(colv, (uint32_t)(lo < 0 ? 0 : lo), vfull),
                __riscv_vmsleu_vx_u32m8_b4(colv, (uint32_t)hi, vfull), vfull);
        }
        __riscv_vsm_v_b4(cmask[kw], m, vfull);
    }
    const ptrdiff_t plane_sz = (ptrdiff_t)H * W;
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const _Float16 *plane = input + ((size_t)n * C + c) * (size_t)plane_sz;
            const _Float16 *wc = weight + (size_t)c * KH * KW;
            const float b = bias ? (float)bias[c] : 0.0f;
            _Float16 *oplane = output + ((size_t)n * C + c) * (size_t)plane_sz;
            for (int oh0 = 0; oh0 < H; oh0 += R) {
                const int rows = (H - oh0 < R) ? H - oh0 : R;
                const size_t vl = (size_t)rows * (size_t)W;
                vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(b, vl);
                for (int kh = 0; kh < KH; kh++) {
                    const int ih0 = oh0 + kh - PH;          /* input row of lane-row 0 */
                    if (ih0 + rows - 1 < 0 || ih0 > H - 1) continue;
                    const int rfull = (ih0 >= 0 && ih0 + rows - 1 <= H - 1);
                    vbool4_t rm = __riscv_vmclr_m_b4(vl);
                    if (!rfull) {
                        /* valid lane-rows r: 0 <= ih0 + r <= H - 1 */
                        const int rlo = ih0 < 0 ? -ih0 : 0, rhi = H - 1 - ih0;
                        rm = __riscv_vmand_mm_b4(
                            __riscv_vmsgeu_vx_u32m8_b4(rowv, (uint32_t)rlo, vl),
                            __riscv_vmsleu_vx_u32m8_b4(rowv, (uint32_t)rhi, vl), vl);
                    }
                    const ptrdiff_t roff = (ptrdiff_t)ih0 * W;
                    for (int kw = 0; kw < KW; kw++) {
                        if (cfull[kw] < 0) continue;
                        const _Float16 wv = wc[kh * KW + kw];
                        const _Float16 *base = plane + (roff + kw - PW);
                        if (rfull && cfull[kw]) {
                            vfloat16m4_t x = __riscv_vle16_v_f16m4(base, vl);
                            acc = __riscv_vfwmacc_vf_f32m8(acc, wv, x, vl);
                        } else {
                            vbool4_t m = __riscv_vlm_v_b4(cmask[kw], vl);
                            if (!rfull) m = __riscv_vmand_mm_b4(m, rm, vl);
                            vfloat16m4_t x = __riscv_vle16_v_f16m4_m(m, base, vl);
                            acc = __riscv_vfwmacc_vf_f32m8_mu(m, acc, wv, x, vl);
                        }
                    }
                }
                __riscv_vse16_v_f16m4(oplane + (size_t)oh0 * W,
                                      __riscv_vfncvt_f_f_w_f16m4(acc, vl), vl);
            }
        }
    }
    return 1;
}

/* one tap on one accumulator, masked if partial */
#define TAP(acc, rowp, kw, wv) do { \
    int lo_ = PW - (kw); lo_ = lo_ <= 0 ? 0 : lo_; int hi_ = IW - 1 - (kw) + PW; \
    if (lo_ < ow0) { lo_ = ow0; } if (hi_ > last) { hi_ = last; } \
    if (lo_ <= hi_) { const _Float16 *b_ = (rowp) + ow0 + (kw) - PW; \
      if (lo_ == ow0 && hi_ == last) acc = __riscv_vfwmacc_vf_f32m8(acc, wv, __riscv_vle16_v_f16m4(b_, vlh), vl); \
      else { vbool4_t m_ = __riscv_vmand_mm_b4(__riscv_vmsgeu_vx_u32m8_b4(lane, (uint32_t)(lo_ - ow0), vl), \
                                               __riscv_vmsleu_vx_u32m8_b4(lane, (uint32_t)(hi_ - ow0), vl), vl); \
             acc = __riscv_vfwmacc_vf_f32m8_mu(m_, acc, wv, __riscv_vle16_v_f16m4_m(m_, b_, vlh), vl); } } } while (0)

/* Wide rows, stride 1 (K1 board bench dwbench2 "2row": -13 to -23 % on FastDepth's 224/112/56
 * planes): two output rows (oh, oh+1) per pass, s1 only; input row ih serves tap kh of row oh and
 * tap kh-1 of row oh+1, interleaved so the two accumulator chains alternate. */
static void mb_dw_2row(const _Float16 *input, const _Float16 *weight, const _Float16 *bias, _Float16 *output,
                       int C, int IH, int IW, int KH, int KW, int PH, int PW)
{
    const int OH = IH + 2 * PH - KH + 1, OW = IW + 2 * PW - KW + 1;
    for (int c = 0; c < C; c++) {
        const _Float16 *plane = input + (size_t)c * IH * IW, *wc = weight + (size_t)c * KH * KW;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 *op = output + (size_t)c * OH * OW;
        for (int oh = 0; oh < OH; oh += 2) {
            const int two = oh + 1 < OH;
            size_t vl;
            for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
                vl = __riscv_vsetvl_e32m8((size_t)(OW - ow0)); size_t vlh = __riscv_vsetvl_e16m4((size_t)(OW - ow0));
                const int last = ow0 + (int)vl - 1;
                vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
                vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(b, vl), a1 = a0;
                /* rows kh = 0..KH: input row ih = oh - PH + kh. Row oh uses kh in [0,KH), row oh+1 uses kh-1. */
                for (int kh = 0; kh <= KH; kh++) {
                    const int ih = oh - PH + kh;
                    if (ih < 0 || ih >= IH) continue;
                    const _Float16 *row = plane + (size_t)ih * IW;
                    for (int kw = 0; kw < KW; kw++) {
                        if (kh < KH) TAP(a0, row, kw, wc[kh * KW + kw]);
                        if (two && kh >= 1) TAP(a1, row, kw, wc[(kh - 1) * KW + kw]);
                    }
                }
                __riscv_vse16_v_f16m4(op + (size_t)oh * OW + ow0, __riscv_vfncvt_f_f_w_f16m4(a0, vlh), vlh);
                if (two) __riscv_vse16_v_f16m4(op + (size_t)(oh + 1) * OW + ow0, __riscv_vfncvt_f_f_w_f16m4(a1, vlh), vlh);
            }
        }
    }
}


/* 5x5 stride-1 "same" depthwise, OW > 32 (idle-opt, K1 hart-0 bench dw1.log, 2026-12-02: 64 @224^2 38.4 -> 31.3 ms,
 * 128 @112^2 22.8 -> 20.1, 256 @56^2 14.8 -> 10.8; 28^2 stays on the packed-rows path): row sliding. Per column chunk
 * (e32m4) and group of 5 output rows, each in-range input row segment is loaded once per kw (masked at the column edges)
 * and feeds every output row of the group that uses it (a0..a4). Per output the taps arrive in (kh, kw) order from the
 * bias (rows ascending = kh ascending), out-of-range taps skipped as in the reference: bit-exact. */
static inline vbool8_t mb_dw5_mask(int c0, int kw, int P, int W, size_t vl)
{
    const vuint32m4_t lane = __riscv_vid_v_u32m4(vl);
    const int lo = P - kw - c0, hi = W + P - kw - c0;
    return __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u32m4_b8(lane, lo < 0 ? 0u : (unsigned)lo, vl),
                               __riscv_vmsltu_vx_u32m4_b8(lane, hi < 0 ? 0u : (unsigned)hi, vl), vl);
}
#define MB_DW5_ACC(I, AI) do { const int o_ = o0 + (I), kh_ = r - o_ + 2; \
    if (kh_ >= 0 && kh_ < 5 && o_ < H) { const _Float16 wt_ = wc[kh_ * 5 + kw]; \
        AI = full ? __riscv_vfwmacc_vf_f32m4(AI, wt_, xv, vl) : __riscv_vfwmacc_vf_f32m4_mu(mk, AI, wt_, xv, vl); } } while (0)
#define MB_DW5_ST(I, AI) do { if (o0 + (I) < H) __riscv_vse16_v_f16m2(y + (size_t)(o0 + (I)) * W + c0, __riscv_vfncvt_f_f_w_f16m2(AI, vl), vl); } while (0)
__attribute__((noinline, unused)) static void mb_dw5_slide(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
{
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * H * W, *wc = w + (size_t)c * 25;
        _Float16 *y = out + (size_t)c * H * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        for (int c0 = 0; c0 < W;) {
            const size_t vl = __riscv_vsetvl_e32m4(W - c0);
            for (int o0 = 0; o0 < H; o0 += 5) {
                vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0;
                const int r0 = o0 - 2 < 0 ? 0 : o0 - 2, r1 = o0 + 6 < H - 1 ? o0 + 6 : H - 1;
                for (int r = r0; r <= r1; r++) {
                    const _Float16 *xr = x + (size_t)r * W + c0;
                    for (int kw = 0; kw < 5; kw++) {
                        const int full = c0 + kw - 2 >= 0 && c0 + (int)vl + kw - 2 <= W;
                        const vbool8_t mk = full ? __riscv_vmset_m_b8(vl) : mb_dw5_mask(c0, kw, 2, W, vl);
                        const vfloat16m2_t xv = full ? __riscv_vle16_v_f16m2(xr + kw - 2, vl) : __riscv_vle16_v_f16m2_m(mk, xr + kw - 2, vl);
                        MB_DW5_ACC(0, a0); MB_DW5_ACC(1, a1); MB_DW5_ACC(2, a2); MB_DW5_ACC(3, a3); MB_DW5_ACC(4, a4);
                    }
                }
                MB_DW5_ST(0, a0); MB_DW5_ST(1, a1); MB_DW5_ST(2, a2); MB_DW5_ST(3, a3); MB_DW5_ST(4, a4);
            }
            c0 += (int)vl;
        }
    }
}

/* 5x5 stride-1 "same", OW > 32, unrolled (idle-opt, K1 hart-0 bench dwbench2 du3.log, 2026-12-02: 64 @224^2 27.1 ->
 * 11.9 ms, 128 @112^2 17.5 -> 8.6, 256 @56^2 9.2 -> 4.1; byte-identical to mb_dw5_slide on every shape tried): the same
 * row sliding (9 input rows feed 5 output rows, e32m4) with the channel's 25 weights in FP registers and the 9 x 5 x 5
 * pattern fully unrolled, so the loop has no scalar weight loads and no per-output tap checks. Column-edge chunks
 * (MODE bit 0 left: kw 0 / 1 partial; bit 1 right: kw 3 / 4 partial) mask those loads and FMAs (mask-undisturbed);
 * boundary row groups skip the rows outside the plane (rlo / rhi) and store only the rows that exist. Per output the
 * taps still arrive in (kh, kw) order from the bias, out-of-range taps skipped: bit-exact. GCC: the pre-RA scheduler
 * hoists the 45 row loads and spills the accumulators (501 spill instructions), so it is off for these functions;
 * O3 because the harness builds kernels at -O2, where only two of the four edge modes are specialised (60 spills). */
#if defined(__GNUC__) && !defined(__clang__)
#define MB_DW5U_ATTR __attribute__((optimize("O3", "no-schedule-insns")))
#else
#define MB_DW5U_ATTR
#endif
#define MB_DW5U_MASKED(kw) (((MODE & 1) && (kw) < 2) || ((MODE & 2) && (kw) > 2))
#define MB_DW5U_MK(kw) ((kw) == 0 ? mk0 : (kw) == 1 ? mk1 : (kw) == 3 ? mk3 : mk4)
static inline __attribute__((always_inline)) MB_DW5U_ATTR void
mb_dw5u_group(const int MODE, const _Float16 *xr0, const int W, const _Float16 *wr, const float b, _Float16 *y0, const size_t vl,
              const vbool8_t mk0, const vbool8_t mk1, const vbool8_t mk3, const vbool8_t mk4, const int rlo, const int rhi, const int nout)
{
    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0;
#pragma GCC unroll 9
    for (int R = 0; R < 9; R++) {
        if (R < rlo || R > rhi) continue;
        const _Float16 *xr = xr0 + (ptrdiff_t)R * W;
#pragma GCC unroll 5
        for (int kw = 0; kw < 5; kw++) {
            const vfloat16m2_t xv = MB_DW5U_MASKED(kw) ? __riscv_vle16_v_f16m2_m(MB_DW5U_MK(kw), xr + kw - 2, vl)
                                                       : __riscv_vle16_v_f16m2(xr + kw - 2, vl);
#define MB_DW5U_ACC(I, AI) do { const int kh_ = R - (I); if (kh_ >= 0 && kh_ <= 4) { \
                if (MB_DW5U_MASKED(kw)) AI = __riscv_vfwmacc_vf_f32m4_mu(MB_DW5U_MK(kw), AI, wr[kh_ * 5 + kw], xv, vl); \
                else AI = __riscv_vfwmacc_vf_f32m4(AI, wr[kh_ * 5 + kw], xv, vl); } } while (0)
            MB_DW5U_ACC(0, a0); MB_DW5U_ACC(1, a1); MB_DW5U_ACC(2, a2); MB_DW5U_ACC(3, a3); MB_DW5U_ACC(4, a4);
#undef MB_DW5U_ACC
        }
    }
    __riscv_vse16_v_f16m2(y0, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
    if (nout > 1) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)W, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
    if (nout > 2) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)2 * W, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
    if (nout > 3) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)3 * W, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
    if (nout > 4) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)4 * W, __riscv_vfncvt_f_f_w_f16m2(a4, vl), vl);
}
__attribute__((noinline)) MB_DW5U_ATTR static void mb_dw5_unroll(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
{
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * H * W, *wc = w + (size_t)c * 25;
        _Float16 *y = out + (size_t)c * H * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 wr[25];
#pragma GCC unroll 25
        for (int k = 0; k < 25; k++) wr[k] = wc[k];
        for (int c0 = 0; c0 < W;) {
            const size_t vl = __riscv_vsetvl_e32m4(W - c0);
            const int mode = (c0 - 2 < 0) | ((c0 + (int)vl + 2 > W) << 1);
            const vbool8_t mk0 = mb_dw5_mask(c0, 0, 2, W, vl), mk1 = mb_dw5_mask(c0, 1, 2, W, vl);
            const vbool8_t mk3 = mb_dw5_mask(c0, 3, 2, W, vl), mk4 = mb_dw5_mask(c0, 4, 2, W, vl);
            for (int o0 = 0; o0 < H; o0 += 5) {
                const int rlo = o0 < 2 ? 2 - o0 : 0, rhi = o0 + 6 > H - 1 ? H - 1 - o0 + 2 : 8, nout = H - o0 < 5 ? H - o0 : 5;
                const _Float16 *xr0 = x + ((ptrdiff_t)o0 - 2) * W + c0;
                _Float16 *y0 = y + (size_t)o0 * W + c0;
                switch (mode) {
                case 0: mb_dw5u_group(0, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 1: mb_dw5u_group(1, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 2: mb_dw5u_group(2, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                default: mb_dw5u_group(3, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                }
            }
            c0 += (int)vl;
        }
    }
}

#ifdef MB_CORE_SATURN
__attribute__((noinline)) MB_DW5U_ATTR static void mb_dw5_unroll_rows(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
{
    /* fs-kernels (Saturn, 16 KiB L1D): row groups outermost, column chunks inner, so the 9 input rows of a group
     * (9 x W x 2 B: 4 KB at W = 224) are read from L2 once and reused by every chunk (the kw = 0..4 overlap reaches
     * into the neighbouring chunks' lines); the previous chunk-outer order streamed each row line from L2 once per chunk
     * pass and walked the plane column-wise. Same groups, same operations per output: byte-identical. */
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * H * W, *wc = w + (size_t)c * 25;
        _Float16 *y = out + (size_t)c * H * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 wr[25];
#pragma GCC unroll 25
        for (int k = 0; k < 25; k++) wr[k] = wc[k];
        for (int o0 = 0; o0 < H; o0 += 5) {
            const int rlo = o0 < 2 ? 2 - o0 : 0, rhi = o0 + 6 > H - 1 ? H - 1 - o0 + 2 : 8, nout = H - o0 < 5 ? H - o0 : 5;
            for (int c0 = 0; c0 < W;) {
                const size_t vl = __riscv_vsetvl_e32m4(W - c0);
                const int mode = (c0 - 2 < 0) | ((c0 + (int)vl + 2 > W) << 1);
                const _Float16 *xr0 = x + ((ptrdiff_t)o0 - 2) * W + c0;
                _Float16 *y0 = y + (size_t)o0 * W + c0;
                if (mode == 0) {
                    const vbool8_t z = __riscv_vmclr_m_b8(vl);
                    mb_dw5u_group(0, xr0, W, wr, b, y0, vl, z, z, z, z, rlo, rhi, nout);
                } else {
                    const vbool8_t mk0 = mb_dw5_mask(c0, 0, 2, W, vl), mk1 = mb_dw5_mask(c0, 1, 2, W, vl);
                    const vbool8_t mk3 = mb_dw5_mask(c0, 3, 2, W, vl), mk4 = mb_dw5_mask(c0, 4, 2, W, vl);
                    switch (mode) {
                    case 1: mb_dw5u_group(1, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                    case 2: mb_dw5u_group(2, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                    default: mb_dw5u_group(3, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                    }
                }
                c0 += (int)vl;
            }
        }
    }
}
#endif

#ifndef MB_DW_NO_S2SEG
/* 3x3 stride-2 pad-1 depthwise, IH = 2*OH, IW = 2*OW (idle-opt, 2026-12-02). The generic path loads every tap with a
 * stride-2 vlse16. Here, per (channel, output row, input row kh), ONE segment load (vlseg2e16) splits the input row
 * into its even (E[j] = row[2j]) and odd (O[j] = row[2j+1]) columns: tap kw = 1 reads E, kw = 2 reads O and kw = 0 reads
 * row[2ow - 1] = O[ow - 1], i.e. O slid up one lane (vfslide1up with the previous chunk's last odd element). The nine
 * weights stay in FP registers. Per output: acc = bias, then (kh, kw) in the reference's order; the out-of-range taps
 * (kh = 0 of output row 0, kw = 0 of output column 0) are skipped, the latter with a mask-undisturbed vfwmacc: bit-exact.
 * LMUL: the smallest of m2 / m4 / m8 (fp32 accumulator) whose VLMAX covers OW, else m8 chunks (K1: m8 for 56 columns
 * 1.08 ms vs two m4 chunks 2.34 ms). Hart benches dws2bench (dws2.log, k3dws2*.log), byte for byte equal, FastDepth's
 * encoder.2/4/7/14 (C x IH = 96 x 112, 144 x 56, 192 x 28, 576 x 14): K1 X60 -72 / -83 / -89 / -83 %, K3 X100 -68 / -83 / -89 /
 * -71 %, K3 A100 -94 / -94 / -94 / -87 % (the stride-2 vlse16 path took 38.7 ms there for the first). -DMB_DW_NO_S2SEG = old. */
#define MB_DWS2_BODY(L, H, BN) \
    for (int oh = 0; oh < OH; oh++) { \
        size_t vl; \
        for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) { \
            vl = __riscv_vsetvl_e32##L((size_t)(OW - ow0)); \
            vfloat32##L##_t acc = __riscv_vfmv_v_f_f32##L(b, vl); \
            const vbool##BN##_t m0 = __riscv_vmsne_vx_u32##L##_b##BN(__riscv_vid_v_u32##L(vl), 0, vl); /* lane >= 1 */ \
            for (int kh = 0; kh < 3; kh++) { \
                const int ih = 2 * oh - 1 + kh; \
                if (ih < 0) continue; \
                const _Float16 *row = plane + (size_t)ih * IW; \
                const vfloat16##H##x2_t eo = __riscv_vlseg2e16_v_f16##H##x2(row + 2 * ow0, vl); \
                const vfloat16##H##_t e = __riscv_vget_v_f16##H##x2_f16##H(eo, 0), o = __riscv_vget_v_f16##H##x2_f16##H(eo, 1); \
                const _Float16 prev = ow0 ? row[2 * ow0 - 1] : (_Float16)0.0f; \
                const vfloat16##H##_t op = __riscv_vfslide1up_vf_f16##H(o, prev, vl); \
                const _Float16 w0 = kh == 0 ? k00 : kh == 1 ? k10 : k20, w1 = kh == 0 ? k01 : kh == 1 ? k11 : k21, \
                               w2 = kh == 0 ? k02 : kh == 1 ? k12 : k22; \
                if (ow0) acc = __riscv_vfwmacc_vf_f32##L(acc, w0, op, vl); \
                else acc = __riscv_vfwmacc_vf_f32##L##_mu(m0, acc, w0, op, vl); \
                acc = __riscv_vfwmacc_vf_f32##L(acc, w1, e, vl); \
                acc = __riscv_vfwmacc_vf_f32##L(acc, w2, o, vl); \
            } \
            __riscv_vse16_v_f16##H(oplane + (size_t)oh * OW + ow0, __riscv_vfncvt_f_f_w_f16##H(acc, vl), vl); \
        } \
    }
__attribute__((noinline, section(".text.mb_dw3s2"))) static void mb_dw3s2(const _Float16 *input, const _Float16 *weight, const _Float16 *bias, _Float16 *output, int C, int IH, int IW)
{
    const int OH = IH / 2, OW = IW / 2;
    for (int c = 0; c < C; c++) {
        const _Float16 *plane = input + (size_t)c * IH * IW, *wc = weight + (size_t)c * 9;
        _Float16 *oplane = output + (size_t)c * OH * OW;
        const float b = bias ? (float)bias[c] : 0.0f;
        const _Float16 k00 = wc[0], k01 = wc[1], k02 = wc[2], k10 = wc[3], k11 = wc[4], k12 = wc[5], k20 = wc[6], k21 = wc[7], k22 = wc[8];
        if ((size_t)OW <= __riscv_vsetvlmax_e32m2()) { MB_DWS2_BODY(m2, m1, 16) }
        else if ((size_t)OW <= __riscv_vsetvlmax_e32m4()) { MB_DWS2_BODY(m4, m2, 8) }
        else { MB_DWS2_BODY(m8, m4, 4) }
    }
}
#endif

#ifndef MB_DW3_NORING
/* 3x3 stride-1 pad-1 "same" depthwise, wide rows (idle-opt, 2026-12-02; FastDepth encoder.1 32 @112^2, encoder.3 144 @56^2,
 * encoder.5/6 192 @28^2). Per column chunk, a rolling ring of three accumulators walks down the rows: input row r feeds
 * output r+1 (kh 0), r (kh 1) and r-1 (kh 2), and output r-1 is stored after row r, so every input row segment is loaded
 * once per kw (3 loads per output row instead of 9). The nine weights stay in FP registers; column-edge chunks (MODE bit 0
 * left: kw 0 lane 0, bit 1 right: kw 2 last lane) mask those loads and FMAs (mask-undisturbed). Per output: acc = bias,
 * then rows ascending (= kh) and kw ascending, out-of-range taps skipped: bit-exact to the reference. Before the column
 * passes, the plane (or a 32-row band of it, halo rows included, when the plane exceeds 32 KB) is read once sequentially
 * (vector loads into a discarded OR): the column passes otherwise take a demand miss per row on the in-order core (K1 hart
 * bench dw3bench d35: 32 @112^2 1.196 ms with the input plane streamed vs 0.588 ms with it cache-resident; the sequential
 * read streams at ~8 GB/s). LMUL: m8 when one e32m8 vector covers the row at >= 75 % fill and m4 does not (K1: 48 < W <= 64;
 * 144 @56^2 1.29 -> 1.07 ms in dw3bench), else m4. Taken for W >= max(24, VLMAX(e32m4) / 2); narrower rows keep the
 * packed-rows path (K3 X100: W 16 / 20 were +51 / +17 % on 20-row planes). Hart benches dw3ab (this function vs the previous
 * file, 31 shapes incl. bands, H = 1..3, W = 15..513, byte for byte equal with and without bias): K1 X60 32 @112^2 2.53 ->
 * 0.76 ms, 144 @56^2 3.13 -> 1.24, 192 @28^2 0.60 -> 0.40; K3 X100 0.72 -> 0.40, 1.16 -> 0.48, 0.17 -> 0.16; K3 A100 (VLEN
 * 1024: W >= 64) 32 @112^2 1.41 -> 0.61, W 64..513 -38..-61 %. -DMB_DW3_NORING = the previous paths. */
#define MB_DW3R_L1B 32768
#define MB_DW3R_BAND 32
#define MB_DW3R_MASKED(kw) (((MODE & 1) && (kw) == 0) || ((MODE & 2) && (kw) == 2))
#define MB_DW3R_F(L, AI, kh, kw, XV) do { if (MB_DW3R_MASKED(kw)) \
        AI = __riscv_vfwmacc_vf_f32##L##_mu((kw) == 0 ? mL : mR, AI, wr[(kh) * 3 + (kw)], XV, vl); \
    else AI = __riscv_vfwmacc_vf_f32##L(AI, wr[(kh) * 3 + (kw)], XV, vl); } while (0)
#define MB_DW3R_LD(H, xr, kw) ((kw) == 0 ? ((MODE & 1) ? __riscv_vle16_v_f16##H##_m(mL, (xr) - 1, vl) : __riscv_vle16_v_f16##H((xr) - 1, vl)) \
    : (kw) == 1 ? __riscv_vle16_v_f16##H((xr), vl) \
    : ((MODE & 2) ? __riscv_vle16_v_f16##H##_m(mR, (xr) + 1, vl) : __riscv_vle16_v_f16##H((xr) + 1, vl)))
/* a halo row (above / below the band): its three taps (kh) into AI */
#define MB_DW3R_ROW1(L, H, AI, xr, kh) do { MB_DW3R_F(L, AI, kh, 0, MB_DW3R_LD(H, xr, 0)); \
    MB_DW3R_F(L, AI, kh, 1, MB_DW3R_LD(H, xr, 1)); MB_DW3R_F(L, AI, kh, 2, MB_DW3R_LD(H, xr, 2)); } while (0)
/* row r, tap kw: P = output r-1 (kh 2), Q = output r (kh 1), N = output r+1 (kh 0) */
#define MB_DW3R_K(L, H, P, Q, N, r, kw) do { const vfloat16##H##_t xk_ = MB_DW3R_LD(H, xr, kw); \
    if ((r) >= 1) MB_DW3R_F(L, P, 2, kw, xk_); \
    MB_DW3R_F(L, Q, 1, kw, xk_); \
    if ((r) + 1 < Hh) MB_DW3R_F(L, N, 0, kw, xk_); } while (0)
#define MB_DW3R_STEP(L, H, P, Q, N, r) do { const _Float16 *xr = x + (ptrdiff_t)(r) * W; \
    MB_DW3R_K(L, H, P, Q, N, r, 0); MB_DW3R_K(L, H, P, Q, N, r, 1); MB_DW3R_K(L, H, P, Q, N, r, 2); \
    if ((r) >= 1) { __riscv_vse16_v_f16##H(y + (ptrdiff_t)((r) - 1) * W, __riscv_vfncvt_f_f_w_f16##H(P, vl), vl); \
                    P = __riscv_vfmv_v_f_f32##L(b, vl); } } while (0)
#define MB_DW3R_ST(H, A) __riscv_vse16_v_f16##H(y + (ptrdiff_t)(r - 1) * W, __riscv_vfncvt_f_f_w_f16##H(A, vl), vl)
/* one column chunk of a band of Hh output rows; top / bot: the halo row above / below exists */
#define MB_DW3R_COL(NAME, L, H, BN) \
static inline __attribute__((always_inline)) MB_DW5U_ATTR void \
NAME(const int MODE, const _Float16 *x, const int Hh, const int W, const _Float16 *wr, const float b, _Float16 *y, \
     const size_t vl, const vbool##BN##_t mL, const vbool##BN##_t mR, const int top, const int bot) \
{ \
    vfloat32##L##_t P = __riscv_vfmv_v_f_f32##L(b, vl), Q = P, N = P; \
    if (top) MB_DW3R_ROW1(L, H, Q, x - W, 0); \
    int r = 0; \
    for (; r + 3 <= Hh; r += 3) { \
        MB_DW3R_STEP(L, H, P, Q, N, r); MB_DW3R_STEP(L, H, Q, N, P, r + 1); MB_DW3R_STEP(L, H, N, P, Q, r + 2); \
    } \
    if (r < Hh) { \
        MB_DW3R_STEP(L, H, P, Q, N, r); r++; \
        if (r < Hh) { MB_DW3R_STEP(L, H, Q, N, P, r); r++; \
                      if (bot) { MB_DW3R_ROW1(L, H, N, x + (ptrdiff_t)Hh * W, 2); } MB_DW3R_ST(H, N); } \
        else { if (bot) { MB_DW3R_ROW1(L, H, Q, x + (ptrdiff_t)Hh * W, 2); } MB_DW3R_ST(H, Q); } \
    } else { if (bot) { MB_DW3R_ROW1(L, H, P, x + (ptrdiff_t)Hh * W, 2); } MB_DW3R_ST(H, P); } \
}
#define MB_DW3R_DRV(NAME, COL, L, BN) \
__attribute__((noinline)) MB_DW5U_ATTR static void NAME(const _Float16 *in, const _Float16 *w, const _Float16 *bias, \
                                                       _Float16 *out, int C, int Hh, int W) \
{ \
    for (int c = 0; c < C; c++) { \
        const _Float16 *x = in + (size_t)c * Hh * W, *wc = w + (size_t)c * 9; \
        _Float16 *y = out + (size_t)c * Hh * W; \
        const float b = bias ? (float)bias[c] : 0.0f; \
        _Float16 wr[9]; \
        _Pragma("GCC unroll 9") for (int k = 0; k < 9; k++) wr[k] = wc[k]; \
        const int band = (size_t)Hh * W * sizeof(_Float16) > MB_DW3R_L1B ? MB_DW3R_BAND : Hh; \
        for (int o_lo = 0; o_lo < Hh; o_lo += band) { \
            const int hb = Hh - o_lo < band ? Hh - o_lo : band, top = o_lo > 0, bot = o_lo + hb < Hh; \
            const _Float16 *xb = x + (size_t)o_lo * W; \
            _Float16 *yb = y + (size_t)o_lo * W; \
            mb_dw3r_touch(xb - (top ? W : 0), (size_t)(hb + top + bot) * W); \
            for (int c0 = 0; c0 < W;) { \
                const size_t vl = __riscv_vsetvl_e32##L((size_t)(W - c0)); \
                const int mode = (c0 == 0) | ((c0 + (int)vl == W) << 1); \
                const vbool##BN##_t mL = __riscv_vmsne_vx_u32##L##_b##BN(__riscv_vid_v_u32##L(vl), 0, vl); \
                const vbool##BN##_t mR = __riscv_vmsne_vx_u32##L##_b##BN(__riscv_vid_v_u32##L(vl), (uint32_t)vl - 1, vl); \
                switch (mode) { \
                case 0: COL(0, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot); break; \
                case 1: COL(1, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot); break; \
                case 2: COL(2, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot); break; \
                default: COL(3, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot); break; \
                } \
                c0 += (int)vl; \
            } \
        } \
    } \
}
/* sequential read of n halves into L1 (the loaded values only feed a discarded OR) */
static inline void mb_dw3r_touch(const _Float16 *p, size_t n)
{
    vuint16m8_t sk = __riscv_vmv_v_x_u16m8(0, __riscv_vsetvlmax_e16m8());
    for (size_t o = 0; o < n;) {
        const size_t tv = __riscv_vsetvl_e16m8(n - o);
        sk = __riscv_vor_vv_u16m8_tu(sk, sk, __riscv_vle16_v_u16m8((const uint16_t *)p + o, tv), tv);
        o += tv;
    }
    volatile uint16_t sink = __riscv_vmv_x_s_u16m8_u16(sk);
    (void)sink;
}
MB_DW3R_COL(mb_dw3r4_col, m4, m2, 8)
MB_DW3R_DRV(mb_dw3r4, mb_dw3r4_col, m4, 8)
MB_DW3R_COL(mb_dw3r8_col, m8, m4, 4)
MB_DW3R_DRV(mb_dw3r8, mb_dw3r8_col, m8, 4)
#endif

#ifndef MB_DW_NO_S2G
/* hw-suite fs-nets (2026-12-04): general stride-2 depthwise (any KH, KW <= 8, PH, PW, odd or even IH / IW). The generic
 * path loads every tap with a stride-2 vlse16, which the FireSim Saturn runs at ~10 cycles / element (LR-ASPP-S: 5x5 s2
 * 96 ch @23x40 5.75 ms, 288 ch @12x20 4.53 ms, 3x3 s2 72 ch @45x80 4.28 ms). Here a tap with column offset
 * d = kw - PW reads row[2 ow + d] = phase (d & 1) of the unit-stride segment load vlseg2e16 at row + 2 (ow + (d >> 1)), so
 * one segment load serves the (up to) two taps with the same d >> 1. Lanes are masked (load: lanes whose two elements lie
 * in the row; tap: lanes whose element lies in the row, mask-undisturbed vfwmacc = the reference's skip); with odd IW
 * the one lane whose even element is the row's last element and whose odd element would be past the row gets it by
 * vfmerge, so nothing outside the row is read. Out-of-range rows are skipped. Per output: acc = bias, then (kh, kw) in
 * the reference's order: bit-exact. Per-chunk lane masks are computed once per layer (vsm / vlm). -DMB_DW_NO_S2G = old. */
#define MB_S2G_MAXK 8
#define MB_S2G_MB 32
#define MB_DWS2G_BODY(L, H, BN) { \
    size_t vl; \
    for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) { \
        vl = __riscv_vsetvl_e32##L((size_t)(OW - ow0)); \
        const vuint32##L##_t lane = __riscv_vid_v_u32##L(vl); \
        for (int kw = 0; kw < KW; kw++) { \
            const int d = kw - PW; \
            int lo = (d >= 0 ? 0 : (-d + 1) / 2) - ow0, hi = IW - 1 - d >= 0 ? (IW - 1 - d) / 2 - ow0 : -1; \
            if (lo < 0) lo = 0; if (hi > (int)vl - 1) hi = (int)vl - 1; \
            tk[kw] = lo > hi ? 0 : (lo == 0 && hi == (int)vl - 1) ? 1 : 2; \
            if (tk[kw] == 2) __riscv_vsm_v_b##BN(mk[kw], __riscv_vmand_mm_b##BN( \
                __riscv_vmsgeu_vx_u32##L##_b##BN(lane, (uint32_t)lo, vl), __riscv_vmsleu_vx_u32##L##_b##BN(lane, (uint32_t)hi, vl), vl), vl); \
        } \
        for (int q = qlo; q <= qhi; q++) { \
            const int b0 = ow0 + q, i = q - qlo; \
            int lo = -b0, hi = IW >= 2 ? (IW - 2) / 2 - b0 : -1; \
            if (IW < 2) lo = 1, hi = 0; \
            if (lo < 0) lo = 0; if (hi > (int)vl - 1) hi = (int)vl - 1; \
            tq[i] = lo > hi ? 0 : (lo == 0 && hi == (int)vl - 1) ? 1 : 2; \
            if (tq[i] == 2) __riscv_vsm_v_b##BN(mq[i], __riscv_vmand_mm_b##BN( \
                __riscv_vmsgeu_vx_u32##L##_b##BN(lane, (uint32_t)lo, vl), __riscv_vmsleu_vx_u32##L##_b##BN(lane, (uint32_t)hi, vl), vl), vl); \
            pj[i] = -1; \
            if (IW & 1) { const int j = (IW - 1) / 2 - b0; if (j >= 0 && j < (int)vl) pj[i] = j; } \
        } \
        for (int c = 0; c < C; c++) { \
            const _Float16 *plane = input + (size_t)c * IH * IW, *wc = weight + (size_t)c * KH * KW; \
            _Float16 *oplane = output + (size_t)c * OH * OW; \
            const float b = bias ? (float)bias[c] : 0.0f; \
            for (int oh = 0; oh < OH; oh++) { \
                vfloat32##L##_t acc = __riscv_vfmv_v_f_f32##L(b, vl); \
                for (int kh = 0; kh < KH; kh++) { \
                    const int ih = oh * 2 - PH + kh; \
                    if (ih < 0 || ih >= IH) continue; \
                    const _Float16 *row = plane + (size_t)ih * IW; \
                    vfloat16##H##_t E = __riscv_vfmv_v_f_f16##H((_Float16)0.0f, vl), O = E; \
                    int cq = -100000; \
                    for (int kw = 0; kw < KW; kw++) { \
                        if (!tk[kw]) continue; \
                        const int d = kw - PW, q = d >> 1, i = q - qlo; \
                        if (q != cq) { \
                            const _Float16 *base = row + 2 * (ow0 + q); \
                            if (tq[i] == 1) { \
                                const vfloat16##H##x2_t eo = __riscv_vlseg2e16_v_f16##H##x2(base, vl); \
                                E = __riscv_vget_v_f16##H##x2_f16##H(eo, 0); O = __riscv_vget_v_f16##H##x2_f16##H(eo, 1); \
                            } else if (tq[i] == 2) { \
                                const vfloat16##H##x2_t eo = __riscv_vlseg2e16_v_f16##H##x2_m(__riscv_vlm_v_b##BN(mq[i], vl), base, vl); \
                                E = __riscv_vget_v_f16##H##x2_f16##H(eo, 0); O = __riscv_vget_v_f16##H##x2_f16##H(eo, 1); \
                            } \
                            if (pj[i] >= 0) E = __riscv_vfmerge_vfm_f16##H(E, row[IW - 1], \
                                __riscv_vmseq_vx_u16##H##_b##BN(__riscv_vid_v_u16##H(vl), (uint16_t)pj[i], vl), vl); \
                            cq = q; \
                        } \
                        const _Float16 wv = wc[kh * KW + kw]; \
                        const vfloat16##H##_t x = (d & 1) ? O : E; \
                        if (tk[kw] == 1) acc = __riscv_vfwmacc_vf_f32##L(acc, wv, x, vl); \
                        else acc = __riscv_vfwmacc_vf_f32##L##_mu(__riscv_vlm_v_b##BN(mk[kw], vl), acc, wv, x, vl); \
                    } \
                } \
                __riscv_vse16_v_f16##H(oplane + (size_t)oh * OW + ow0, __riscv_vfncvt_f_f_w_f16##H(acc, vl), vl); \
            } \
        } \
    } }
__attribute__((noinline, section(".text.mb_dws2g"))) static int mb_dws2g(const _Float16 *input, const _Float16 *weight,
    const _Float16 *bias, _Float16 *output, int C, int IH, int IW, int KH, int KW, int PH, int PW, int OH, int OW)
{
    if (KW > MB_S2G_MAXK || KW < 1 || PW < 0 || PW >= KW || __riscv_vsetvlmax_e32m8() > 8 * MB_S2G_MB) return 0;
    const int qlo = (0 - PW) >> 1, qhi = (KW - 1 - PW) >> 1;
    unsigned char mk[MB_S2G_MAXK][MB_S2G_MB], mq[MB_S2G_MAXK][MB_S2G_MB];
    int tk[MB_S2G_MAXK], tq[MB_S2G_MAXK], pj[MB_S2G_MAXK];
    if ((size_t)OW <= __riscv_vsetvlmax_e32m2()) MB_DWS2G_BODY(m2, m1, 16)
    else if ((size_t)OW <= __riscv_vsetvlmax_e32m4()) MB_DWS2G_BODY(m4, m2, 8)
    else MB_DWS2G_BODY(m8, m4, 4)
    return 1;
}
#endif

void kernel_depthwise_conv2d_f16(const _Float16 *input, const _Float16 *weight,
                                 const _Float16 *bias, _Float16 *output,
                                 int N, int IC, int IH, int IW, int OC,
                                 int KH, int KW, int SH, int SW,
                                 int PH, int PW)
{
    (void)IC;
    const int OH = (IH + 2 * PH - KH) / SH + 1;
    const int OW = (IW + 2 * PW - KW) / SW + 1;
    if (OH <= 0 || OW <= 0) return;
#ifndef MB_DW_NO_SLIDE5
#ifdef MB_CORE_SATURN
    /* FireSim Saturn V256D128 (fs-kernels, FPGA per-dispatch A/B, FastDepth_224 / fd128): row-group-outer order
     * (mb_dw5_unroll_rows) and the unrolled path from 24 columns (28^2: 4.97 -> 3.80 ms vs packed rows); 14^2 stays on
     * packed rows. -DMB_DW5_SAT_MINW=33 restores the K1 threshold. */
#ifndef MB_DW5_SAT_MINW
#define MB_DW5_SAT_MINW 24
#endif
    if (KH == 5 && KW == 5 && SH == 1 && SW == 1 && PH == 2 && PW == 2 && OH == IH && OW == IW && OW >= MB_DW5_SAT_MINW) {
        for (int n = 0; n < N; n++)
            mb_dw5_unroll_rows(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * IH * IW, OC, IH, IW);
        return;
    }
#endif
    if (KH == 5 && KW == 5 && SH == 1 && SW == 1 && PH == 2 && PW == 2 && OH == IH && OW == IW && OW > 32) {
        for (int n = 0; n < N; n++)
#ifndef MB_DW5_NOUNROLL
            mb_dw5_unroll(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * IH * IW, OC, IH, IW);
#else
            mb_dw5_slide(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * IH * IW, OC, IH, IW);
#endif
        return;
    }
#endif
#ifndef MB_DW_NO_S2SEG
    if (KH == 3 && KW == 3 && SH == 2 && SW == 2 && PH == 1 && PW == 1 && IH == 2 * OH && IW == 2 * OW) {
        for (int n = 0; n < N; n++)
            mb_dw3s2(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * OH * OW, OC, IH, IW);
        return;
    }
#endif
#ifndef MB_DW_NO_S2G
    if (SH == 2 && SW == 2 && OW >= 8) {
        int done = 1;
        for (int n = 0; n < N && done; n++)
            done = mb_dws2g(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * OH * OW, OC, IH, IW,
                            KH, KW, PH, PW, OH, OW);
        if (done) return;
    }
#endif
#ifndef MB_DW3_NORING
    if (KH == 3 && KW == 3 && SH == 1 && SW == 1 && PH == 1 && PW == 1 && OH == IH && OW == IW &&
        OW >= 24 && (size_t)OW * 2 >= __riscv_vsetvlmax_e32m4()) {
        const size_t v4 = __riscv_vsetvlmax_e32m4(), v8 = __riscv_vsetvlmax_e32m8();
        const int m8 = (size_t)OW > v4 && (size_t)OW <= v8 && (size_t)OW * 4 > v8 * 3;
        for (int n = 0; n < N; n++)
            (m8 ? mb_dw3r8 : mb_dw3r4)(input + (size_t)n * OC * IH * IW, weight, bias, output + (size_t)n * OC * IH * IW, OC, IH, IW);
        return;
    }
#endif
    if (SH == 1 && SW == 1 && OH == IH && OW == IW &&
        mb_dw_packed_rows(input, weight, bias, output, N, OC, IH, IW, KH, KW, PH, PW))
        return;
    if (OW < 8) {
        mb_dw_oc_vec(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW);
        return;
    }
    if (SH == 1 && SW == 1) {
        for (int n = 0; n < N; n++)
            mb_dw_2row(input + (size_t)n * OC * IH * IW, weight, bias,
                       output + (size_t)n * OC * OH * OW, OC, IH, IW, KH, KW, PH, PW);
        return;
    }
    const ptrdiff_t sstride = (ptrdiff_t)SW * (ptrdiff_t)sizeof(_Float16);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < OC; c++) {
            const _Float16 *plane = input + ((size_t)n * OC + c) * IH * IW;
            const _Float16 *wc = weight + (size_t)c * KH * KW;
            const float b = bias ? (float)bias[c] : 0.0f;
            _Float16 *oplane = output + ((size_t)n * OC + c) * OH * OW;
            for (int oh = 0; oh < OH; oh++) {
                size_t vl;
                for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
                    const size_t n_elem = (size_t)(OW - ow0);
                    vl = __riscv_vsetvl_e32m8(n_elem);
                    size_t vlh = __riscv_vsetvl_e16m4(n_elem);
                    const int last = ow0 + (int)vl - 1;
                    vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(b, vl);
                    vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        const _Float16 *row = plane + (size_t)ih * IW;
                        for (int kw = 0; kw < KW; kw++) {
                            const int num_lo = PW - kw;
                            int lo = (num_lo <= 0) ? 0 : (num_lo + SW - 1) / SW;
                            const int num_hi = IW - 1 - kw + PW;
                            if (num_hi < 0) continue;
                            int hi = num_hi / SW;
                            if (lo < ow0) lo = ow0;
                            if (hi > last) hi = last;
                            if (lo > hi) continue;
                            const _Float16 wv = wc[kh * KW + kw];
                            const _Float16 *base = row + (ptrdiff_t)ow0 * SW + kw - PW;
                            if (lo == ow0 && hi == last) {
                                vfloat16m4_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m4(base, vlh)
                                    : __riscv_vlse16_v_f16m4(base, sstride, vlh);
                                acc = __riscv_vfwmacc_vf_f32m8(acc, wv, x, vl);
                            } else {
                                vbool4_t m = __riscv_vmand_mm_b4(
                                    __riscv_vmsgeu_vx_u32m8_b4(lane, (uint32_t)(lo - ow0), vl),
                                    __riscv_vmsleu_vx_u32m8_b4(lane, (uint32_t)(hi - ow0), vl), vl);
                                vfloat16m4_t x = (SW == 1)
                                    ? __riscv_vle16_v_f16m4_m(m, base, vlh)
                                    : __riscv_vlse16_v_f16m4_m(m, base, sstride, vlh);
                                acc = __riscv_vfwmacc_vf_f32m8_mu(m, acc, wv, x, vl);
                            }
                        }
                    }
                    __riscv_vse16_v_f16m4(oplane + (size_t)oh * OW + ow0,
                                          __riscv_vfncvt_f_f_w_f16m4(acc, vlh), vlh);
                }
            }
        }
    }
}
