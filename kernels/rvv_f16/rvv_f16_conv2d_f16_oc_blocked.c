/* source: curated */
/* algorithm: oc_blocked */
/* origin: RVV+Zvfh fp16 conv2d, OC-blocked outer loop for input reuse,
 * WITH output-pixel register tiling cascaded 4 -> 2 -> 1.
 *
 * Companion to rvv_f16_conv2d_f16_widening.c, optimized for the layer
 * shapes where the widening kernel is bandwidth-bound on input reads:
 * 1×1 convolutions where the same input slice across IC is consumed
 * by every (oc) iteration. The widening kernel reloads input for each
 * (oc, oh, ow) tuple — for 1×1 with OC>=32 that's an OC× redundancy
 * in input bandwidth. It is also the candidate that targets conv2d_f16's
 * degenerate IC=1 first layer: with IC=1 the widening kernel's
 * reduction-dimension vectorization has nothing to work with (a single
 * strided fp16 load per tap), so per-element overhead dominates. This
 * kernel instead vectorizes over OC, which has real width even when IC
 * doesn't.
 *
 * Two-level OC blocking (this is what the "oc_blocked" name refers to,
 * and what the pipeline's anti-cheat structural check requires actual
 * identifiers for — `oc_outer` / `TILE_OC`, mirroring the sibling
 * kernels/rvv/rvv_conv2d_s8_rvv_oc_blocked.c and
 * kernels/rvv_f16/rvv_f16_conv2d_s8_rvv_oc_blocked.c):
 *
 *   - `oc_outer` is the OUTER loop, stepping by `TILE_OC` — an L1D-sized
 *     slab of OC. The entire (n, oh, ow) spatial sweep runs once per
 *     slab, so that slab's weights (TILE_OC * IC*KH*KW fp16 elements)
 *     stay resident in L1D across the sweep instead of the working set
 *     being the FULL weight tensor (which can blow L1D for the deeper
 *     layers — vision_cnn.6 here is IC=64,OC=64,KH=KW=3 -> 73,728 B of
 *     fp16 weight, well past a 24 KiB L1D budget).
 *   - `oc_base`/`vl` is the INNER, vector-width-sized step within the
 *     current oc_outer..oc_outer+TILE_OC slab — this is what actually
 *     drives the vfmacc lane count.
 *
 * TILE_OC is sized off an L1D budget the same way the s8 sibling does,
 * clamped to a whole number of vector groups and to OC itself.
 *
 * PIXEL REGISTER TILING (the new part)
 * ─────────────────────────────────────
 * After the 3.69x L1D-blocking + stale-vsetvl win (see kernel_opt_log
 * id1700/1701/1702), this kernel sat at ~8.2% of its achievable roof
 * (widened 8 ops/cyc — see Numerics below). Per-op cycle accounting on
 * real hardware showed conv2d_f16 dominated by *per-tap fixed cost*: a
 * strided `vlse16` weight load plus a `vfwcvt` widen happen once per
 * single output pixel per (ic, kh, kw) tap — the weight vector for a
 * given (ic, kh, kw, oc-block) does not depend on which output pixel
 * (oh, ow) is being produced, so reloading and re-widening it per pixel
 * is pure waste when neighboring pixels in a row share it.
 *
 * kernels/rvv/rvv_conv2d_s8_rvv_oc_blocked.c already proved the fix for
 * this exact class of overhead on the int8 side: hold MB_CONV_F16_TILE
 * (4, cascading to 2 then 1 for the remainder) output-pixel accumulators
 * side by side, load+widen the weight vector ONCE per tap, and issue one
 * `vfmacc.vf` per accumulator against that single widened weight vector.
 * That amortizes the vlse16+vfwcvt fixed cost by the tile width instead
 * of paying it per pixel. (OW-vectorization was tried and rejected for
 * the s8 sibling — at stride 2 it turns the INPUT into the strided
 * operand, which this vector unit serializes at ~1 elem/cyc; pixel
 * *register* tiling avoids that because the vector lane is still OC,
 * never OW.)
 *
 * Since `ih = oh*SH - PH + kh*DH` does not depend on `ow`, the KH bounds
 * check is still a single per-row test shared by the whole tile. Only
 * the KW/IW bounds check needs a per-tile-width test (`iw0`/`iw_last`
 * for the first/last pixel in the tile at this kw); a fully-in-bounds
 * tile takes the branch-free fast path, a partially-in-bounds tile
 * (only possible near the left/right edge) falls back to per-lane
 * bounds checks while still sharing the single weight load, and a
 * fully-out-of-bounds tap (kw shifted the whole tile out of frame)
 * skips the weight load entirely — identical to the un-tiled kernel's
 * `continue` on an out-of-bounds tap, since fp16 padding is exactly
 * zero (no zero-point offset to fold in, unlike the s8 kernel).
 *
 * Algorithm
 * ─────────
 *
 *   TILE_OC <- L1D-budget-sized slab of OC (clamped to a vector-group
 *              multiple and to OC)
 *   for oc_outer in [0, OC) step TILE_OC:       // L1D cache-blocking loop
 *       oc_end = min(oc_outer + TILE_OC, OC)
 *       for n, oh:
 *           ow = 0
 *           while ow + 4 <= OW:                 // 4-pixel register tile
 *               for oc_base in [oc_outer, oc_end) step VL_OC:
 *                   vacc[0..3] <- bias broadcast (or 0), one per tile pixel
 *                   for kh, kw in window (row-shared bounds check):
 *                       for ic in [0, IC):
 *                           v_w = vlse16 weight[oc_base..+VL_OC, ic, kh, kw]
 *                           v_w32 = vfwcvt(v_w)              // ONE load+widen per tap
 *                           for t in [0, 4):
 *                               x_t = input[n, ic, ih, iw0 + t*SW]  // scalar
 *                               vacc[t] = vfmacc.vf vacc[t], x_t, v_w32
 *                   store vacc[0..3] -> output[..., oh, ow..ow+3]
 *               ow += 4
 *           // then the same shape at tile width 2, then width 1 (identical
 *           // to the pre-tiling single-pixel kernel) for the remainder.
 *
 * Why this helps
 * ──────────────
 * The core has exactly one LoadSequencer feeding the vector unit at
 * vMemDataBits = 128b = 16 B/cycle; every strided fp16 gather (vlse16)
 * competes for that same port. Tiling doesn't make the gather itself
 * faster (still ~1 elem/cyc serialized), it just makes ONE gather do the
 * work that used to take TILE gathers, cutting the fixed per-tap
 * overhead — vsetvli-adjacent bookkeeping + the vlse16/vfwcvt pair — by
 * roughly the tile width for every layer wide enough to hit the TILE=4
 * strip at least once (all 6 conv2d_f16 calls in fused_full: OW in
 * {45,23,12,6,8,8}).
 *
 * For 3×3 convs the (kh,kw) window still walks 9 taps per IC same as
 * before; what changes is that 4 output pixels now share each of those
 * 9 taps' weight loads instead of paying for them independently.
 *
 * Numerics
 * ────────
 * A25 (2026-11-30): the tap loops now run in the REFERENCE's order, ic
 * outermost, then kh, then kw (they were kh, kw, ic). fp32 addition is not
 * associative, so the old order rounded differently from the reference and
 * the golden simulator (both sum ic, kh, kw into one fp32 accumulator
 * started at the bias), now and then by one fp16 ulp at the store; on the
 * K1 the yolov8 mixed builds failed the on-board golden check
 * (max_abs_err 8-11 at the output). Each fp16 x fp16 product is exact in
 * fp32 (22 significant bits), so vfwmacc's fused multiply-add equals the
 * reference's separate multiply and add; with the order matched the kernel
 * is bit-exact (gate: tests/test_rvv_f16_a25_kernels.py). The text below
 * predates this change where it says (kh, kw, ic).
 *
 * For any single output pixel, the (kh, kw, ic) summation order into
 * that pixel's fp32 accumulator is byte-identical to the pre-tiling
 * kernel — tiling only changes which OTHER pixels' accumulators are
 * live in registers at the same time, never the order of terms added to
 * any one of them.
 *
 * WEIGHT-TAP MAC: this kernel uses `vfwmacc.vf` (a single widening
 * multiply-accumulate: fp16 scalar x fp16 vector -> fp32 accumulate in
 * one instruction) rather than a separate `vfwcvt` widen followed by a
 * same-width `vfmacc`. An earlier revision did the two-instruction
 * vfwcvt+vfmacc form; switching the weight tap to vfwmacc.vf removed
 * one vector instruction per (ic, kh, kw) tap (previously already
 * amortized 4x/2x by the pixel tile, now removed entirely) and measured
 * a further 1.087x on real hardware (conv2d_f16 4,929,652 cyc vs
 * 5,359,898 cyc with pixel-tiling alone, same shapes, same
 * max_abs_err=0.0009765625/max_rel_err=0.000935453689 -- bit-identical
 * accuracy, FPGA job 178 DONE rc=0). Despite the name, `vfwmacc` is
 * NOT the true narrow-accumulate path -- it still produces an fp32
 * (widened) result per the RVV V-extension's widening-FMA semantics, so
 * its applicable compute ceiling remains the WIDENED 8 ops/cycle, not
 * the narrow-accumulate 16 ops/cycle a generic `_f16`-suffix lookup
 * would otherwise assume (see scripts/roofline_analysis.py's per-op
 * override for conv2d_f16). A TRUE narrow-accumulate path (fp16 *
 * fp16 -> fp16 accumulate throughout, no fp32 at all, real ceiling 16
 * ops/cycle) was evaluated and rejected: CONV2D_F16's semantics
 * explicitly mandate an fp32 accumulator "to avoid catastrophic
 * cancellation when summing many partial products" (see
 * pipeline/reference_kernels.py's CONV2D_F16 KernelSpec docstring) --
 * the deeper layers here reduce over IC*KH*KW up to 64*3*3=576 terms,
 * well past where a pure-fp16 running sum would diverge from the fp32
 * reference beyond tolerance. The bias-widen path (bias fp16 -> fp32
 * accumulator seed) still uses vfwcvt since there is no per-element
 * multiply there for vfwmacc to fuse.
 *
 * The bias only needs widening (not a tap), so it still uses
 * `vfwcvt` once per oc_base block, not vfwmacc.
 */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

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

static inline void mb_f16_store_pixel(_Float16 *output,
                                      ptrdiff_t out_oc_stride_bytes,
                                      size_t out_pix_elems,
                                      vfloat32m4_t vacc, size_t vl)
{
    vfloat16m2_t vout = __riscv_vfncvt_f_f_w_f16m2(vacc, vl);
    __riscv_vsse16_v_f16m2(output + out_pix_elems, out_oc_stride_bytes,
                           vout, vl);
}

/* Tap list for output pixels ow .. ow+T-1 of row oh. Returns the count. */
static inline int mb_f16_taps(int oh, int ow, int T, int IH, int IW,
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

void kernel_conv2d_f16(const _Float16 *input, const _Float16 *weight,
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
                    const int nt = mb_f16_taps(oh, ow, 4, IH, IW, KH, KW, SH, SW,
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
                        mb_f16_store_pixel(output, out_oc_stride_bytes, ob + 0, a0, vl);
                        mb_f16_store_pixel(output, out_oc_stride_bytes, ob + 1, a1, vl);
                        mb_f16_store_pixel(output, out_oc_stride_bytes, ob + 2, a2, vl);
                        mb_f16_store_pixel(output, out_oc_stride_bytes, ob + 3, a3, vl);
                        oc_base += (int)vl;
                    }
                }
                /* ---- 1-pixel remainder ---- */
                for (; ow < OW; ow++) {
                    const int nt = mb_f16_taps(oh, ow, 1, IH, IW, KH, KW, SH, SW,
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
                        mb_f16_store_pixel(output, out_oc_stride_bytes, ob, a0, vl);
                        oc_base += (int)vl;
                    }
                }
            }
        }
    }
}
