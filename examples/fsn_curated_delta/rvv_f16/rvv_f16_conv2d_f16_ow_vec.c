/* source: curated */
/* algorithm: ow_vec */
/* accuracy_class: bit_exact */
#define MB_CORE_SATURN   /* FireSim Saturn curated copy (fs-kernels): Saturn-tuned paths */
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
#include <stdlib.h>

/* FireSim Saturn V256D128 (fs-kernels, FPGA per-dispatch A/B on FastDepth_224): the IC-blocked deep 1x1 (mb_cf16_kb1x1)
 * loses to the flat path there (1280->512 @14^2 41.2 -> 36.7 ms, 512->256 @28^2 29.0 -> 27.0, 128->64 @112^2 29.7 -> 26.5;
 * 4 MiB LLC), so MB_CORE_SATURN builds take the flat path for every 1x1 (both byte-identical). */
#if defined(MB_CORE_SATURN) && !defined(MB_CF16_KEEP_KB) && !defined(MB_CF16_NOKB)
#define MB_CF16_NOKB
#endif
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

/* Flat 1x1/s1/p0 (K1 board bench gemm1x1 round 3, cold and warm: "c6_pf4_32k"): output channels in
 * groups whose weights fit 32 KB; per group the pixel-chunk loop is outside the OC tile loop, so a
 * chunk's IC input vectors come from DRAM once per group. 6-wide OC tiles (4-wide and 1-wide
 * remainders) share each input vector; prefetch.r of the input row 4 planes ahead hides the in-order
 * X60's load-use latency. Per output: acc = bias, ic = 0..IC-1 in order: bit-exact. */
static inline __attribute__((always_inline)) void mb_cf16_flat_t(const _Float16*in,const _Float16*weight,const _Float16*bias,_Float16*out,int IC,size_t P,size_t p0,size_t vl,size_t vlh,int oc0,int noc){
 const int c0=oc0+(0<noc?0:noc-1); vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c0]:0.0f,vl); const _Float16*q0=weight+(size_t)c0*IC;
 const int c1=oc0+(1<noc?1:noc-1); vfloat32m4_t a1=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c1]:0.0f,vl); const _Float16*q1=weight+(size_t)c1*IC;
 const int c2=oc0+(2<noc?2:noc-1); vfloat32m4_t a2=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c2]:0.0f,vl); const _Float16*q2=weight+(size_t)c2*IC;
 const int c3=oc0+(3<noc?3:noc-1); vfloat32m4_t a3=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c3]:0.0f,vl); const _Float16*q3=weight+(size_t)c3*IC;
 const int c4=oc0+(4<noc?4:noc-1); vfloat32m4_t a4=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c4]:0.0f,vl); const _Float16*q4=weight+(size_t)c4*IC;
 const int c5=oc0+(5<noc?5:noc-1); vfloat32m4_t a5=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c5]:0.0f,vl); const _Float16*q5=weight+(size_t)c5*IC;
 const _Float16*xp=in+p0; int ic=0;
 for(;ic<IC;ic++){ if(ic+0+4<IC) __builtin_prefetch(xp+(size_t)(4+0)*P,0,3); vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); a0=__riscv_vfwmacc_vf_f32m4(a0,q0[ic+0],x,vl); a1=__riscv_vfwmacc_vf_f32m4(a1,q1[ic+0],x,vl); a2=__riscv_vfwmacc_vf_f32m4(a2,q2[ic+0],x,vl); a3=__riscv_vfwmacc_vf_f32m4(a3,q3[ic+0],x,vl); a4=__riscv_vfwmacc_vf_f32m4(a4,q4[ic+0],x,vl); a5=__riscv_vfwmacc_vf_f32m4(a5,q5[ic+0],x,vl); xp+=P; }
 _Float16*op=out+(size_t)oc0*P+p0;
 if(0<noc) __riscv_vse16_v_f16m2(op+(size_t)0*P,__riscv_vfncvt_f_f_w_f16m2(a0,vlh),vlh);
 if(1<noc) __riscv_vse16_v_f16m2(op+(size_t)1*P,__riscv_vfncvt_f_f_w_f16m2(a1,vlh),vlh);
 if(2<noc) __riscv_vse16_v_f16m2(op+(size_t)2*P,__riscv_vfncvt_f_f_w_f16m2(a2,vlh),vlh);
 if(3<noc) __riscv_vse16_v_f16m2(op+(size_t)3*P,__riscv_vfncvt_f_f_w_f16m2(a3,vlh),vlh);
 if(4<noc) __riscv_vse16_v_f16m2(op+(size_t)4*P,__riscv_vfncvt_f_f_w_f16m2(a4,vlh),vlh);
 if(5<noc) __riscv_vse16_v_f16m2(op+(size_t)5*P,__riscv_vfncvt_f_f_w_f16m2(a5,vlh),vlh);
}
static inline __attribute__((always_inline)) void mb_cf16_flat_t4(const _Float16*in,const _Float16*weight,const _Float16*bias,_Float16*out,int IC,size_t P,size_t p0,size_t vl,size_t vlh,int oc0,int noc){
 const int c0=oc0+(0<noc?0:noc-1); vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c0]:0.0f,vl); const _Float16*q0=weight+(size_t)c0*IC;
 const int c1=oc0+(1<noc?1:noc-1); vfloat32m4_t a1=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c1]:0.0f,vl); const _Float16*q1=weight+(size_t)c1*IC;
 const int c2=oc0+(2<noc?2:noc-1); vfloat32m4_t a2=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c2]:0.0f,vl); const _Float16*q2=weight+(size_t)c2*IC;
 const int c3=oc0+(3<noc?3:noc-1); vfloat32m4_t a3=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c3]:0.0f,vl); const _Float16*q3=weight+(size_t)c3*IC;
 const _Float16*xp=in+p0; int ic=0;
 for(;ic<IC;ic++){ if(ic+0+4<IC) __builtin_prefetch(xp+(size_t)(4+0)*P,0,3); vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); a0=__riscv_vfwmacc_vf_f32m4(a0,q0[ic+0],x,vl); a1=__riscv_vfwmacc_vf_f32m4(a1,q1[ic+0],x,vl); a2=__riscv_vfwmacc_vf_f32m4(a2,q2[ic+0],x,vl); a3=__riscv_vfwmacc_vf_f32m4(a3,q3[ic+0],x,vl); xp+=P; }
 _Float16*op=out+(size_t)oc0*P+p0;
 if(0<noc) __riscv_vse16_v_f16m2(op+(size_t)0*P,__riscv_vfncvt_f_f_w_f16m2(a0,vlh),vlh);
 if(1<noc) __riscv_vse16_v_f16m2(op+(size_t)1*P,__riscv_vfncvt_f_f_w_f16m2(a1,vlh),vlh);
 if(2<noc) __riscv_vse16_v_f16m2(op+(size_t)2*P,__riscv_vfncvt_f_f_w_f16m2(a2,vlh),vlh);
 if(3<noc) __riscv_vse16_v_f16m2(op+(size_t)3*P,__riscv_vfncvt_f_f_w_f16m2(a3,vlh),vlh);
}
static inline __attribute__((always_inline)) void mb_cf16_flat_t1(const _Float16*in,const _Float16*weight,const _Float16*bias,_Float16*out,int IC,size_t P,size_t p0,size_t vl,size_t vlh,int oc0,int noc){
 const int c0=oc0+(0<noc?0:noc-1); vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c0]:0.0f,vl); const _Float16*q0=weight+(size_t)c0*IC;
 const _Float16*xp=in+p0; int ic=0;
 for(;ic<IC;ic++){ if(ic+0+4<IC) __builtin_prefetch(xp+(size_t)(4+0)*P,0,3); vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); a0=__riscv_vfwmacc_vf_f32m4(a0,q0[ic+0],x,vl); xp+=P; }
 _Float16*op=out+(size_t)oc0*P+p0;
 if(0<noc) __riscv_vse16_v_f16m2(op+(size_t)0*P,__riscv_vfncvt_f_f_w_f16m2(a0,vlh),vlh);
}
static void mb_cf16_flat1x1(const _Float16*in,const _Float16*weight,const _Float16*bias,_Float16*out,int IC,int OC,int plane){
 const size_t P=(size_t)plane; int G=(int)(32768/((size_t)IC*2)); G=(G/6)*6; if(G<6)G=6;
 for(int g0=0;g0<OC;g0+=G){ const int g1=g0+G<OC?g0+G:OC; size_t vl;
  for(size_t p0=0;p0<P;p0+=vl){ vl=__riscv_vsetvl_e32m4(P-p0); size_t vlh=__riscv_vsetvl_e16m2(P-p0); int oc0=g0;
   for(;oc0+6<=g1;oc0+=6) mb_cf16_flat_t(in,weight,bias,out,IC,P,p0,vl,vlh,oc0,6);
   for(;oc0+1<g1;oc0+=4) mb_cf16_flat_t4(in,weight,bias,out,IC,P,p0,vl,vlh,oc0,g1-oc0<4?g1-oc0:4);
   if(oc0<g1) mb_cf16_flat_t1(in,weight,bias,out,IC,P,p0,vl,vlh,oc0,1);
 }}}

/* Packed rows for "same" stride-1 KxK layers (OH = IH, OW = IW, 2*OW <= VLMAX e32m8): R = VLMAX/OW
 * whole output rows per e32m8 vector, 2 output channels per tile, one unit-stride load of R*OW
 * input elements per (ic, kh, kw) shared by both channels. Padding columns use per-kw lane masks
 * (vsm/vlm), padding rows a row mask in the edge chunks. K1 board bench c3bench "pk2": 1.3-3.7x
 * the row kernel on yolov8 nano's 3x3 layers (OW 6-28). Per output: acc = bias, then (ic, kh, kw)
 * in the reference's order, out-of-range taps skipped: bit-exact. Returns 0 if not applicable. */
static int mb_cf16_packed2(const _Float16*input,const _Float16*weight,const _Float16*bias,_Float16*output,int IC,int H,int W,int OC,int K,int P){
 const size_t vlmax=__riscv_vsetvlmax_e32m8(); if(K>16||vlmax>2048||(size_t)W*2>vlmax) return 0;
 const int R=(int)(vlmax/(size_t)W); const size_t vfull=(size_t)R*W, plane=(size_t)H*W; const int KK=K*K;
 uint8_t cmask[16][256]; int cfull[16];
 vuint32m8_t lane=__riscv_vid_v_u32m8(vfull); vuint32m8_t rowv=__riscv_vdivu_vx_u32m8(lane,(uint32_t)W,vfull); vuint32m8_t colv=__riscv_vremu_vx_u32m8(lane,(uint32_t)W,vfull);
 for(int kw=0;kw<K;kw++){ const int lo=P-kw, hi=W-1+P-kw; cfull[kw]=(lo<=0&&hi>=W-1); vbool4_t m;
  if(hi<0||lo>W-1){ m=__riscv_vmclr_m_b4(vfull); cfull[kw]=-1; } else m=__riscv_vmand_mm_b4(__riscv_vmsgeu_vx_u32m8_b4(colv,(uint32_t)(lo<0?0:lo),vfull),__riscv_vmsleu_vx_u32m8_b4(colv,(uint32_t)hi,vfull),vfull);
  __riscv_vsm_v_b4(cmask[kw],m,vfull); }
 for(int oc0=0;oc0<OC;oc0+=2){ const int noc=OC-oc0<2?OC-oc0:2;
  const int c0=oc0+(0<noc?0:noc-1); const _Float16*w0=weight+(size_t)c0*IC*KK; const float b0=bias?(float)bias[c0]:0.0f;
  const int c1=oc0+(1<noc?1:noc-1); const _Float16*w1=weight+(size_t)c1*IC*KK; const float b1=bias?(float)bias[c1]:0.0f;
  for(int oh0=0;oh0<H;oh0+=R){ const int rows=H-oh0<R?H-oh0:R; const size_t vl=(size_t)rows*W;
   vfloat32m8_t a0=__riscv_vfmv_v_f_f32m8(b0,vl);
   vfloat32m8_t a1=__riscv_vfmv_v_f_f32m8(b1,vl);
   for(int ic=0;ic<IC;ic++){ const _Float16*pl=input+(size_t)ic*plane;
    for(int kh=0;kh<K;kh++){ const int ih0=oh0+kh-P; if(ih0+rows-1<0||ih0>H-1) continue; const int rfull=(ih0>=0&&ih0+rows-1<=H-1);
     vbool4_t rm=__riscv_vmclr_m_b4(vl); if(!rfull){ const int rlo=ih0<0?-ih0:0, rhi=H-1-ih0; rm=__riscv_vmand_mm_b4(__riscv_vmsgeu_vx_u32m8_b4(rowv,(uint32_t)rlo,vl),__riscv_vmsleu_vx_u32m8_b4(rowv,(uint32_t)rhi,vl),vl); }
     const ptrdiff_t roff=(ptrdiff_t)ih0*W;
     for(int kw=0;kw<K;kw++){ if(cfull[kw]<0) continue; const int t=kh*K+kw; const _Float16*base=pl+(roff+kw-P);
      if(rfull&&cfull[kw]){ vfloat16m4_t x=__riscv_vle16_v_f16m4(base,vl); a0=__riscv_vfwmacc_vf_f32m8(a0,w0[(size_t)ic*KK+t],x,vl); a1=__riscv_vfwmacc_vf_f32m8(a1,w1[(size_t)ic*KK+t],x,vl); }
      else { vbool4_t m=__riscv_vlm_v_b4(cmask[kw],vl); if(!rfull) m=__riscv_vmand_mm_b4(m,rm,vl); vfloat16m4_t x=__riscv_vle16_v_f16m4_m(m,base,vl); a0=__riscv_vfwmacc_vf_f32m8_mu(m,a0,w0[(size_t)ic*KK+t],x,vl); a1=__riscv_vfwmacc_vf_f32m8_mu(m,a1,w1[(size_t)ic*KK+t],x,vl); }
   }}}
   _Float16*op=output+(size_t)oh0*W;
   if(0<noc) __riscv_vse16_v_f16m4(op+(size_t)(oc0+0)*plane,__riscv_vfncvt_f_f_w_f16m4(a0,vl),vl);
   if(1<noc) __riscv_vse16_v_f16m4(op+(size_t)(oc0+1)*plane,__riscv_vfncvt_f_f_w_f16m4(a1,vl),vl);
 }} return 1; }

/* Generalised packed rows (K1 fp16 round 5), used for "same" stride-2 KxK layers with OW <= 10
 * (K1 board bench c3bench2: 128->256 14->7 s2 29.2 -> 8.3 ms; wider stride-2 rows lose).
 * Output plane H x W (= OH x OW). Each tap (kh, kw) reads plane src[tap] at row offset ro[tap] and
 * column offset co[tap] relative to the output pixel:
 *   stride 1, "same":   src = the input plane, ro = kh - P, co = kw - P;
 *   stride 2, "same", IH = 2*OH, IW = 2*OW: the input plane is first split into its four
 *     (row parity, column parity) planes, each OH x OW; tap (kh, kw) reads parity plane
 *     ((kh-P) & 1, (kw-P) & 1) at ro = (kh-P) >> 1, co = (kw-P) >> 1 (floor).
 * R = VLMAX(e32m8) / W whole output rows per vector (R >= 1), T = 2 output channels per tile.
 * Per output: acc = bias, then (ic, kh, kw) in the reference's order, out-of-range taps skipped:
 * bit-exact (the parity split moves data, it does no arithmetic). */

#ifndef MB_CF16_NO_S2G
/* hw-suite fs-nets (2026-12-04): stride-2 KxK conv with few input channels (LR-ASPP-S stem: 3 -> 16, 3x3 s2 @180x320,
 * 10.9 ms = 0.57 GMAC/s on the oc_blocked path). Same scheme as the depthwise mb_dws2g: a tap with column offset
 * d = kw - PW reads phase (d & 1) of the unit-stride segment load vlseg2e16 at row + 2 (ow + (d >> 1)); load / tap lane masks
 * per chunk (vsm / vlm), the odd-IW last element patched with vfmerge (no read outside the row). Four output channels
 * share every loaded input vector (four fp32 accumulators). Per output: acc = bias, then (ic, kh, kw) in the reference's
 * order, out-of-range taps skipped: bit-exact. -DMB_CF16_NO_S2G = old. */
#define MB_CS2_MAXK 8
#define MB_CS2_MB 32
__attribute__((noinline, section(".text.mb_cf16_s2g"))) static int mb_cf16_s2g(const _Float16 *input, const _Float16 *weight,
    const _Float16 *bias, _Float16 *output, int IC, int IH, int IW, int OC, int KH, int KW, int PH, int PW, int OH, int OW)
{
    if (KW > MB_CS2_MAXK || KW < 1 || PW < 0 || PW >= KW || (OC & 3) || __riscv_vsetvlmax_e32m4() > 8 * MB_CS2_MB) return 0;
    const int qlo = (0 - PW) >> 1, qhi = (KW - 1 - PW) >> 1, KK = KH * KW;
    unsigned char mk[MB_CS2_MAXK][MB_CS2_MB], mq[MB_CS2_MAXK][MB_CS2_MB];
    int tk[MB_CS2_MAXK], tq[MB_CS2_MAXK], pj[MB_CS2_MAXK];
    const size_t wst = (size_t)IC * KK;
    size_t vl;
    for (int ow0 = 0; ow0 < OW; ow0 += (int)vl) {
        vl = __riscv_vsetvl_e32m4((size_t)(OW - ow0));
        const vuint32m4_t lane = __riscv_vid_v_u32m4(vl);
        for (int kw = 0; kw < KW; kw++) {
            const int d = kw - PW;
            int lo = (d >= 0 ? 0 : (-d + 1) / 2) - ow0, hi = IW - 1 - d >= 0 ? (IW - 1 - d) / 2 - ow0 : -1;
            if (lo < 0) lo = 0; if (hi > (int)vl - 1) hi = (int)vl - 1;
            tk[kw] = lo > hi ? 0 : (lo == 0 && hi == (int)vl - 1) ? 1 : 2;
            if (tk[kw] == 2) __riscv_vsm_v_b8(mk[kw], __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u32m4_b8(lane, (uint32_t)lo, vl),
                                                                         __riscv_vmsleu_vx_u32m4_b8(lane, (uint32_t)hi, vl), vl), vl);
        }
        for (int q = qlo; q <= qhi; q++) {
            const int b0 = ow0 + q, i = q - qlo;
            int lo = -b0, hi = IW >= 2 ? (IW - 2) / 2 - b0 : -1;
            if (IW < 2) lo = 1, hi = 0;
            if (lo < 0) lo = 0; if (hi > (int)vl - 1) hi = (int)vl - 1;
            tq[i] = lo > hi ? 0 : (lo == 0 && hi == (int)vl - 1) ? 1 : 2;
            if (tq[i] == 2) __riscv_vsm_v_b8(mq[i], __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u32m4_b8(lane, (uint32_t)lo, vl),
                                                                       __riscv_vmsleu_vx_u32m4_b8(lane, (uint32_t)hi, vl), vl), vl);
            pj[i] = -1;
            if (IW & 1) { const int j = (IW - 1) / 2 - b0; if (j >= 0 && j < (int)vl) pj[i] = j; }
        }
        for (int oc = 0; oc < OC; oc += 4) {
            const _Float16 *w0 = weight + (size_t)oc * wst;
            for (int oh = 0; oh < OH; oh++) {
                vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(bias ? (float)bias[oc] : 0.0f, vl);
                vfloat32m4_t a1 = __riscv_vfmv_v_f_f32m4(bias ? (float)bias[oc + 1] : 0.0f, vl);
                vfloat32m4_t a2 = __riscv_vfmv_v_f_f32m4(bias ? (float)bias[oc + 2] : 0.0f, vl);
                vfloat32m4_t a3 = __riscv_vfmv_v_f_f32m4(bias ? (float)bias[oc + 3] : 0.0f, vl);
                for (int ic = 0; ic < IC; ic++) {
                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * 2 - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        const _Float16 *row = input + ((size_t)ic * IH + ih) * IW;
                        const _Float16 *wk = w0 + ((size_t)ic * KH + kh) * KW;
                        vfloat16m2_t E = __riscv_vfmv_v_f_f16m2((_Float16)0.0f, vl), O = E;
                        int cq = -100000;
                        for (int kw = 0; kw < KW; kw++) {
                            if (!tk[kw]) continue;
                            const int d = kw - PW, q = d >> 1, i = q - qlo;
                            if (q != cq) {
                                const _Float16 *base = row + 2 * (ow0 + q);
                                if (tq[i] == 1) {
                                    const vfloat16m2x2_t eo = __riscv_vlseg2e16_v_f16m2x2(base, vl);
                                    E = __riscv_vget_v_f16m2x2_f16m2(eo, 0); O = __riscv_vget_v_f16m2x2_f16m2(eo, 1);
                                } else if (tq[i] == 2) {
                                    const vfloat16m2x2_t eo = __riscv_vlseg2e16_v_f16m2x2_m(__riscv_vlm_v_b8(mq[i], vl), base, vl);
                                    E = __riscv_vget_v_f16m2x2_f16m2(eo, 0); O = __riscv_vget_v_f16m2x2_f16m2(eo, 1);
                                }
                                if (pj[i] >= 0) E = __riscv_vfmerge_vfm_f16m2(E, row[IW - 1],
                                    __riscv_vmseq_vx_u16m2_b8(__riscv_vid_v_u16m2(vl), (uint16_t)pj[i], vl), vl);
                                cq = q;
                            }
                            const vfloat16m2_t x = (d & 1) ? O : E;
                            const _Float16 k0 = wk[kw], k1 = wk[wst + kw], k2 = wk[2 * wst + kw], k3 = wk[3 * wst + kw];
                            if (tk[kw] == 1) {
                                a0 = __riscv_vfwmacc_vf_f32m4(a0, k0, x, vl); a1 = __riscv_vfwmacc_vf_f32m4(a1, k1, x, vl);
                                a2 = __riscv_vfwmacc_vf_f32m4(a2, k2, x, vl); a3 = __riscv_vfwmacc_vf_f32m4(a3, k3, x, vl);
                            } else {
                                const vbool8_t m = __riscv_vlm_v_b8(mk[kw], vl);
                                a0 = __riscv_vfwmacc_vf_f32m4_mu(m, a0, k0, x, vl); a1 = __riscv_vfwmacc_vf_f32m4_mu(m, a1, k1, x, vl);
                                a2 = __riscv_vfwmacc_vf_f32m4_mu(m, a2, k2, x, vl); a3 = __riscv_vfwmacc_vf_f32m4_mu(m, a3, k3, x, vl);
                            }
                        }
                    }
                }
                _Float16 *op = output + ((size_t)oc * OH + oh) * OW + ow0;
                const size_t pl = (size_t)OH * OW;
                __riscv_vse16_v_f16m2(op, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
                __riscv_vse16_v_f16m2(op + pl, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
                __riscv_vse16_v_f16m2(op + 2 * pl, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
                __riscv_vse16_v_f16m2(op + 3 * pl, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
            }
        }
    }
    return 1;
}
#endif
#define GPK_MAXT 25
#define GPK_MAXC 8
static int mb_cf16_gpk2(const _Float16 *input, const _Float16 *weight, const _Float16 *bias, _Float16 *output,
         int IC, int IH, int IW, int OC, int K, int S, int P, int minR)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    if (K * K > GPK_MAXT || vlmax > 2048 || P != K / 2 || !(K & 1)) return 0;
    int H, W;
    if (S == 1) { H = IH; W = IW; }
    else if (S == 2) { if ((IH & 1) || (IW & 1)) return 0; H = IH / 2; W = IW / 2; }
    else return 0;
    if ((size_t)W * (size_t)minR > vlmax) return 0;
    const int R = (int)(vlmax / (size_t)W);
    const size_t vfull = (size_t)R * W, plane = (size_t)H * W, iplane = (size_t)IH * IW;
    const int KK = K * K;
    int t_src[GPK_MAXT], t_ro[GPK_MAXT], t_ci[GPK_MAXT];
    int cofs[GPK_MAXC], nco = 0;
    for (int kh = 0; kh < K; kh++)
        for (int kw = 0; kw < K; kw++) {
            const int t = kh * K + kw, dr = kh - P, dc = kw - P;
            int co;
            if (S == 1) { t_src[t] = 0; t_ro[t] = dr; co = dc; }
            else { t_src[t] = ((dr & 1) << 1) | (dc & 1); t_ro[t] = dr >> 1; co = dc >> 1; }
            int ci = -1;
            for (int q = 0; q < nco; q++) if (cofs[q] == co) ci = q;
            if (ci < 0) { if (nco == GPK_MAXC) return 0; cofs[nco] = co; ci = nco++; }
            t_ci[t] = ci;
        }
    _Float16 *ph = NULL;
    if (S == 2) {
        ph = (_Float16 *)malloc((size_t)IC * 4 * plane * sizeof(_Float16));
        if (!ph) return 0;
        for (int ic = 0; ic < IC; ic++) {
            const _Float16 *src = input + (size_t)ic * iplane;
            _Float16 *dst = ph + (size_t)ic * 4 * plane;
            for (int y = 0; y < IH; y++) {
                const int pr = y & 1;
                _Float16 *d0 = dst + (size_t)(pr * 2 + 0) * plane + (size_t)(y >> 1) * W;
                _Float16 *d1 = dst + (size_t)(pr * 2 + 1) * plane + (size_t)(y >> 1) * W;
                const _Float16 *row = src + (size_t)y * IW;
                size_t vl;
                for (int x = 0; x < W; x += (int)vl) {
                    vl = __riscv_vsetvl_e16m4((size_t)(W - x));
                    vfloat16m4_t e = __riscv_vlse16_v_f16m4(row + 2 * x, 4, vl);
                    vfloat16m4_t o = __riscv_vlse16_v_f16m4(row + 2 * x + 1, 4, vl);
                    __riscv_vse16_v_f16m4(d0 + x, e, vl);
                    __riscv_vse16_v_f16m4(d1 + x, o, vl);
                }
            }
        }
    }
    uint8_t cmask[GPK_MAXC][256]; int cfull[GPK_MAXC];
    vuint32m8_t lane = __riscv_vid_v_u32m8(vfull);
    vuint32m8_t rowv = __riscv_vdivu_vx_u32m8(lane, (uint32_t)W, vfull);
    vuint32m8_t colv = __riscv_vremu_vx_u32m8(lane, (uint32_t)W, vfull);
    for (int q = 0; q < nco; q++) {
        /* valid columns: 0 <= ow + co <= W-1 */
        const int lo = -cofs[q], hi = W - 1 - cofs[q];
        vbool4_t m;
        if (hi < 0 || lo > W - 1) { m = __riscv_vmclr_m_b4(vfull); cfull[q] = -1; }
        else {
            cfull[q] = (lo <= 0 && hi >= W - 1);
            m = __riscv_vmand_mm_b4(__riscv_vmsgeu_vx_u32m8_b4(colv, (uint32_t)(lo < 0 ? 0 : lo), vfull),
                                    __riscv_vmsleu_vx_u32m8_b4(colv, (uint32_t)hi, vfull), vfull);
        }
        __riscv_vsm_v_b4(cmask[q], m, vfull);
    }
    const _Float16 *srcbase = S == 1 ? input : ph;
    const size_t icstride = S == 1 ? iplane : 4 * plane;
    for (int oc0 = 0; oc0 < OC; oc0 += 2) {
        const int c1 = oc0 + 1 < OC ? oc0 + 1 : oc0;
        const _Float16 *w0 = weight + (size_t)oc0 * IC * KK, *w1 = weight + (size_t)c1 * IC * KK;
        const float b0 = bias ? (float)bias[oc0] : 0.0f, b1 = bias ? (float)bias[c1] : 0.0f;
        for (int oh0 = 0; oh0 < H; oh0 += R) {
            const int rows = H - oh0 < R ? H - oh0 : R;
            const size_t vl = (size_t)rows * W;
            vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(b0, vl), a1 = __riscv_vfmv_v_f_f32m8(b1, vl);
            for (int ic = 0; ic < IC; ic++) {
                const _Float16 *pl = srcbase + (size_t)ic * icstride;
                const _Float16 *wi0 = w0 + (size_t)ic * KK, *wi1 = w1 + (size_t)ic * KK;
                for (int t = 0; t < KK; t++) {
                    const int q = t_ci[t];
                    if (cfull[q] < 0) continue;
                    const int r0 = oh0 + t_ro[t];          /* source row of lane-row 0 */
                    if (r0 + rows - 1 < 0 || r0 > H - 1) continue;
                    const int rfull = (r0 >= 0 && r0 + rows - 1 <= H - 1);
                    const _Float16 *base = pl + (size_t)t_src[t] * plane + ((ptrdiff_t)r0 * W + cofs[q]);
                    if (rfull && cfull[q]) {
                        vfloat16m4_t x = __riscv_vle16_v_f16m4(base, vl);
                        a0 = __riscv_vfwmacc_vf_f32m8(a0, wi0[t], x, vl);
                        a1 = __riscv_vfwmacc_vf_f32m8(a1, wi1[t], x, vl);
                    } else {
                        vbool4_t m = __riscv_vlm_v_b4(cmask[q], vl);
                        if (!rfull) {
                            const int rlo = r0 < 0 ? -r0 : 0, rhi = H - 1 - r0;
                            m = __riscv_vmand_mm_b4(m, __riscv_vmand_mm_b4(
                                    __riscv_vmsgeu_vx_u32m8_b4(rowv, (uint32_t)rlo, vl),
                                    __riscv_vmsleu_vx_u32m8_b4(rowv, (uint32_t)rhi, vl), vl), vl);
                        }
                        vfloat16m4_t x = __riscv_vle16_v_f16m4_m(m, base, vl);
                        a0 = __riscv_vfwmacc_vf_f32m8_mu(m, a0, wi0[t], x, vl);
                        a1 = __riscv_vfwmacc_vf_f32m8_mu(m, a1, wi1[t], x, vl);
                    }
                }
            }
            _Float16 *op = output + (size_t)oh0 * W;
            __riscv_vse16_v_f16m4(op + (size_t)oc0 * plane, __riscv_vfncvt_f_f_w_f16m4(a0, vl), vl);
            if (oc0 + 1 < OC) __riscv_vse16_v_f16m4(op + (size_t)(oc0 + 1) * plane, __riscv_vfncvt_f_f_w_f16m4(a1, vl), vl);
        }
    }
    free(ph);
    return 1;
}

/* (idle-opt) the deep small-plane 1x1 helpers (end of file) live in their own text section: emitted in front of
 * kernel_conv2d_f16 they moved this function's code and the unchanged flat 1x1 path ran ~20 % slower in the FastDepth
 * model (K1 runs new2 / new4 / new5, per-op cycles of dec3.3 / dec4.3 / dec5.3). */
#ifdef MB_CF16_OCVEC
#define MB_CF16_OCV_ATTR __attribute__((noinline, section(".text.mb_cf16_ocvec")))
MB_CF16_OCV_ATTR static const _Float16 *mb_cf16_ocvec_weights(const _Float16 *w, int IC, int OC);
MB_CF16_OCV_ATTR static void mb_cf16_ocvec1x1(const _Float16 *in, const _Float16 *wp, const _Float16 *bias, _Float16 *out,
                                              int IC, int OC, size_t P);
#endif
#ifndef MB_CF16_NOKB
#define MB_CF16_KB_ATTR __attribute__((noinline, section(".text.mb_cf16_kb")))
MB_CF16_KB_ATTR static int mb_cf16_kb1x1(const _Float16 *input, const _Float16 *weight, const _Float16 *bias, _Float16 *output,
                                         int N, int IC, int OC, size_t P, int KB, int pfw, int G);
#endif

#if defined(MB_CF16_OCVEC) || !defined(MB_CF16_NOKB)
/* The OCVEC / IC-blocked 1x1 dispatch lives in the kernel_conv2d_f16 wrapper at the end of the file, and the unchanged body
 * is compiled as its own noinline function: with the dispatch inside the body, GCC spilled the inlined flat1x1 hot loops'
 * pointer registers (3-4 extra ld per iteration), and the large-plane flat 1x1 layers ran ~40 % slower whether or not
 * OCVEC was taken (idle-opt K1 runs ocA, 2026-12-02). */
__attribute__((noinline)) static void mb_cf16_body(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int N, int IC, int IH, int IW, int OC,
                       int KH, int KW, int SH, int SW, int PH, int PW,
                       int DH, int DW)
#else
void kernel_conv2d_f16(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int N, int IC, int IH, int IW, int OC,
                       int KH, int KW, int SH, int SW, int PH, int PW,
                       int DH, int DW)
#endif
{
    const int OH = (IH + 2 * PH - DH * (KH - 1) - 1) / SH + 1;
    const int OW = (IW + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
    if (OH <= 0 || OW <= 0) return;
    if (KH == KW && KH > 1 && PH == PW && SH == 1 && SW == 1 && DH == 1 && DW == 1 &&
        OH == IH && OW == IW) {
        int done = 1;
        for (int n = 0; n < N && done; n++)
            done = mb_cf16_packed2(input + (size_t)n * IC * IH * IW, weight, bias,
                                   output + (size_t)n * OC * OH * OW, IC, IH, IW, OC, KH, PH);
        if (done) return;
    }
    if (KH == KW && KH > 1 && (KH & 1) && PH == PW && PH == KH / 2 && SH == 2 && SW == 2 &&
        DH == 1 && DW == 1 && OW <= 10 && !(IH & 1) && !(IW & 1) &&
        OH == IH / 2 && OW == IW / 2) {
        int done = 1;
        for (int n = 0; n < N && done; n++)
            done = mb_cf16_gpk2(input + (size_t)n * IC * IH * IW, weight, bias,
                                output + (size_t)n * OC * OH * OW, IC, IH, IW, OC, KH, 2, PH, 1);
        if (done) return;
    }
#ifndef MB_CF16_NO_S2G
    if (SH == 2 && SW == 2 && DH == 1 && DW == 1 && IC <= 16 && OW > 10) {
        int done = 1;
        for (int n = 0; n < N && done; n++)
            done = mb_cf16_s2g(input + (size_t)n * IC * IH * IW, weight, bias, output + (size_t)n * OC * OH * OW,
                               IC, IH, IW, OC, KH, KW, PH, PW, OH, OW);
        if (done) return;
    }
#endif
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
         * MB_CF16_L1W bytes; per group, the pixel chunk loop is outside the OC tile loop, so
         * the chunk's IC input vectors are read from DRAM once per group and then hit cache
         * for the group's other tiles (mb_cf16_flat1x1). Per output the accumulation is
         * still ic = 0..IC-1 in order: bit-exact. */
        for (int n = 0; n < N; n++)
            mb_cf16_flat1x1(input + (size_t)n * IC * in_plane, weight, bias,
                            output + (size_t)n * OC * out_plane, IC, OC, (int)out_plane);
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

#ifdef MB_CF16_OCVEC
/* OPT-IN (-DMB_CF16_OCVEC). In the FastDepth model the 1280->512 layer gains 20-25 % (K1 runs new4-new7), but
 * the unchanged large-plane flat 1x1 layers then ran 1-20 % slower (allocation / address placement; static pool new7:
 * +1..+12 %), so the model total did not improve; off by default.
 * Deep small-plane 1x1/s1/p0 (idle-opt, K1 hart-0 bench, 2026-12-02: 1280->512 @14x14 56.4 -> 41.4 ms, 512->256
 * @28x28 19.0 -> 15.7 ms; slower on large planes, hence the IC >= 512 && plane <= 1024 rule): output channels as the
 * vector (32 OC per e32m4), 6 output pixels per tile; per ic one unit-stride load of the repacked weights
 * [32-OC block][ic][32] and 6 vfwmacc.vf with the pixels' input values. Per output the accumulator starts at the bias
 * and adds ic = 0..IC-1 in order: bit-exact. The repack is made once per weight tensor and cached (constant weights;
 * a lock-free table of MB_CF16_OCV_SLOTS entries keyed by the weight pointer, storage bump-allocated from a static
 * pool of MB_CF16_OCV_POOL halves; a full table or pool falls back to flat1x1). */
#ifndef MB_CF16_OCV_SLOTS
#define MB_CF16_OCV_SLOTS 64
#endif
#ifndef MB_CF16_OCV_POOL
#define MB_CF16_OCV_POOL (2u << 20)
#endif
static _Float16 mb_cf16_ocv_pool[MB_CF16_OCV_POOL] __attribute__((aligned(64)));
static size_t mb_cf16_ocv_used;
static const _Float16 *mb_cf16_ocv_key[MB_CF16_OCV_SLOTS];
static _Float16 *mb_cf16_ocv_val[MB_CF16_OCV_SLOTS];
#define MB_CF16_OCV_NONE ((_Float16 *)(uintptr_t)1)
MB_CF16_OCV_ATTR static const _Float16 *mb_cf16_ocvec_weights(const _Float16 *w, int IC, int OC)
{
    for (int i = 0; i < MB_CF16_OCV_SLOTS; i++) {
        const _Float16 *k = __atomic_load_n(&mb_cf16_ocv_key[i], __ATOMIC_ACQUIRE);
        if (k == w) {
            _Float16 *v;
            while (!(v = __atomic_load_n(&mb_cf16_ocv_val[i], __ATOMIC_ACQUIRE))) { }
            return v == MB_CF16_OCV_NONE ? NULL : v;
        }
        if (k) continue;
        const _Float16 *exp = NULL;
        if (!__atomic_compare_exchange_n(&mb_cf16_ocv_key[i], &exp, w, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            i--;                                /* lost the slot: re-examine it */
            continue;
        }
        const int nob = (OC + 31) / 32;
        _Float16 *wp = NULL;                    /* bump allocation from a static pool (MB_CF16_OCV_POOL halves) */
        {
            const size_t need = ((size_t)nob * IC * 32 + 31) & ~(size_t)31;
            const size_t at = __atomic_fetch_add(&mb_cf16_ocv_used, need, __ATOMIC_ACQ_REL);
            if (at + need <= (size_t)MB_CF16_OCV_POOL) wp = mb_cf16_ocv_pool + at;
        }
        if (!wp) {                              /* pool full: mark the slot "no repack" so later calls fall back instead of
                                                 * spinning on a value that never comes (hung FastDepth with a 1 M-half pool) */
            __atomic_store_n(&mb_cf16_ocv_val[i], MB_CF16_OCV_NONE, __ATOMIC_RELEASE);
            return NULL;
        }
        for (int ob = 0; ob < nob; ob++)
            for (int ic = 0; ic < IC; ic++)
                for (int j = 0; j < 32; j++) {
                    const int oc = ob * 32 + j;
                    wp[((size_t)ob * IC + ic) * 32 + j] = oc < OC ? w[(size_t)oc * IC + ic] : (_Float16)0.0f;
                }
        __atomic_store_n(&mb_cf16_ocv_val[i], wp, __ATOMIC_RELEASE);
        return wp;
    }
    return NULL;
}
MB_CF16_OCV_ATTR static void mb_cf16_ocvec1x1(const _Float16 *in, const _Float16 *wp, const _Float16 *bias, _Float16 *out, int IC, int OC,
                             size_t P)
{
    const int nob = (OC + 31) / 32;
    const ptrdiff_t os = (ptrdiff_t)P * (ptrdiff_t)sizeof(_Float16);
    for (int ob = 0; ob < nob; ob++) {
        const int oc0 = ob * 32, noc = OC - oc0 < 32 ? OC - oc0 : 32;
        const size_t vl = __riscv_vsetvl_e32m4(noc);
        const vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + oc0, vl), vl)
                                     : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const _Float16 *wb = wp + (size_t)ob * IC * 32;
        size_t p = 0;
        for (; p + 6 <= P; p += 6) {
            vfloat32m4_t a0 = bv, a1 = bv, a2 = bv, a3 = bv, a4 = bv, a5 = bv;
            const _Float16 *xp = in + p, *wq = wb;
            for (int ic = 0; ic < IC; ic++) {
                const vfloat16m2_t wv = __riscv_vle16_v_f16m2(wq, vl);
                a0 = __riscv_vfwmacc_vf_f32m4(a0, xp[0], wv, vl); a1 = __riscv_vfwmacc_vf_f32m4(a1, xp[1], wv, vl);
                a2 = __riscv_vfwmacc_vf_f32m4(a2, xp[2], wv, vl); a3 = __riscv_vfwmacc_vf_f32m4(a3, xp[3], wv, vl);
                a4 = __riscv_vfwmacc_vf_f32m4(a4, xp[4], wv, vl); a5 = __riscv_vfwmacc_vf_f32m4(a5, xp[5], wv, vl);
                xp += P; wq += 32;
            }
            _Float16 *o = out + (size_t)oc0 * P + p;
            __riscv_vsse16_v_f16m2(o + 0, os, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
            __riscv_vsse16_v_f16m2(o + 1, os, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
            __riscv_vsse16_v_f16m2(o + 2, os, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
            __riscv_vsse16_v_f16m2(o + 3, os, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
            __riscv_vsse16_v_f16m2(o + 4, os, __riscv_vfncvt_f_f_w_f16m2(a4, vl), vl);
            __riscv_vsse16_v_f16m2(o + 5, os, __riscv_vfncvt_f_f_w_f16m2(a5, vl), vl);
        }
        for (; p < P; p++) {
            vfloat32m4_t a0 = bv;
            const _Float16 *xp = in + p, *wq = wb;
            for (int ic = 0; ic < IC; ic++) { a0 = __riscv_vfwmacc_vf_f32m4(a0, xp[0], __riscv_vle16_v_f16m2(wq, vl), vl); xp += P; wq += 32; }
            __riscv_vsse16_v_f16m2(out + (size_t)oc0 * P + p, os, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
        }
    }
}
#endif

#ifndef MB_CF16_NOKB
/* IC-blocked 1x1/s1/p0 for deep inputs (idle-opt K1, 2026-12-02; default, -DMB_CF16_NOKB = the flat path for every 1x1).
 * The flat path (mb_cf16_flat1x1) runs OC groups of <= 32 KB of weights outermost and streams the whole input
 * (IC x P x 2 B) once per group: at 1280 x 196 that is 500 KB, read 43 times through a 512 KB L2 together with the
 * weights, so nearly every input vector comes from DRAM, with plane-stride (392 B) loads that straddle lines (FastDepth
 * dec1.3: 2.3 GMAC/s). Here the pixel chunk (one e32m4 vector) is outermost; per chunk the input is taken in IC blocks of
 * KB rows, each block copied once into a contiguous 64-byte-row scratch (KB x 64 B, L1-resident) and then used by every
 * output-channel tile (6 accumulators, a noinline tile function per LMUL so the hot loop keeps its pointers in
 * registers). Between IC blocks a tile's fp32 accumulators are stored to a per-chunk buffer and reloaded unchanged.
 * Per output: acc = bias, then ic = 0..IC-1 in order, fp32 throughout, one rounding to fp16 at the store: bit-exact
 * (the same operations as the flat path). Returns 0 (caller falls back) if the scratch cannot be allocated. */
#ifndef MB_CF16_KB_SZ
#define MB_CF16_KB_SZ 256
#endif
#define MB_CF16_KB_TILE(SUF, F32, F16, T32, T16, NAR) \
MB_CF16_KB_ATTR static void mb_cf16_kb_t6_##SUF(const _Float16 *xs, size_t XS, const _Float16 *w, size_t IC, int nk, int noc, \
        size_t vl, const _Float16 *bias, const float *pin, float *pout, _Float16 *op, size_t P) \
{ \
    const int j1 = noc > 1 ? 1 : 0, j2 = noc > 2 ? 2 : noc - 1, j3 = noc > 3 ? 3 : noc - 1, j4 = noc > 4 ? 4 : noc - 1, \
              j5 = noc > 5 ? 5 : noc - 1; \
    v##T32##_t a0, a1, a2, a3, a4, a5; \
    if (!pin) { \
        a0 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[0] : 0.0f, vl); a1 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[j1] : 0.0f, vl); \
        a2 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[j2] : 0.0f, vl); a3 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[j3] : 0.0f, vl); \
        a4 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[j4] : 0.0f, vl); a5 = __riscv_vfmv_v_f_##F32(bias ? (float)bias[j5] : 0.0f, vl); \
    } else { \
        a0 = __riscv_vle32_v_##F32(pin, vl); a1 = __riscv_vle32_v_##F32(pin + (size_t)j1 * XS, vl); \
        a2 = __riscv_vle32_v_##F32(pin + (size_t)j2 * XS, vl); a3 = __riscv_vle32_v_##F32(pin + (size_t)j3 * XS, vl); \
        a4 = __riscv_vle32_v_##F32(pin + (size_t)j4 * XS, vl); a5 = __riscv_vle32_v_##F32(pin + (size_t)j5 * XS, vl); \
    } \
    const _Float16 *q0 = w, *q1 = w + (size_t)j1 * IC, *q2 = w + (size_t)j2 * IC, *q3 = w + (size_t)j3 * IC, \
                   *q4 = w + (size_t)j4 * IC, *q5 = w + (size_t)j5 * IC, *xp = xs; \
    for (int k = 0; k < nk; k++) { \
        const v##T16##_t x = __riscv_vle16_v_##F16(xp, vl); \
        a0 = __riscv_vfwmacc_vf_##F32(a0, q0[k], x, vl); a1 = __riscv_vfwmacc_vf_##F32(a1, q1[k], x, vl); \
        a2 = __riscv_vfwmacc_vf_##F32(a2, q2[k], x, vl); a3 = __riscv_vfwmacc_vf_##F32(a3, q3[k], x, vl); \
        a4 = __riscv_vfwmacc_vf_##F32(a4, q4[k], x, vl); a5 = __riscv_vfwmacc_vf_##F32(a5, q5[k], x, vl); \
        xp += XS; \
    } \
    if (op) { \
        __riscv_vse16_v_##F16(op, NAR(a0, vl), vl); \
        if (noc > 1) __riscv_vse16_v_##F16(op + P, NAR(a1, vl), vl); \
        if (noc > 2) __riscv_vse16_v_##F16(op + 2 * P, NAR(a2, vl), vl); \
        if (noc > 3) __riscv_vse16_v_##F16(op + 3 * P, NAR(a3, vl), vl); \
        if (noc > 4) __riscv_vse16_v_##F16(op + 4 * P, NAR(a4, vl), vl); \
        if (noc > 5) __riscv_vse16_v_##F16(op + 5 * P, NAR(a5, vl), vl); \
    } else { \
        __riscv_vse32_v_##F32(pout, a0, vl); \
        if (noc > 1) __riscv_vse32_v_##F32(pout + XS, a1, vl); \
        if (noc > 2) __riscv_vse32_v_##F32(pout + 2 * XS, a2, vl); \
        if (noc > 3) __riscv_vse32_v_##F32(pout + 3 * XS, a3, vl); \
        if (noc > 4) __riscv_vse32_v_##F32(pout + 4 * XS, a4, vl); \
        if (noc > 5) __riscv_vse32_v_##F32(pout + 5 * XS, a5, vl); \
    } \
}
#define MB_CF16_KB_NAR4(a, vl) __riscv_vfncvt_f_f_w_f16m2(a, vl)
#define MB_CF16_KB_NAR2(a, vl) __riscv_vfncvt_f_f_w_f16m1(a, vl)
#define MB_CF16_KB_NAR1(a, vl) __riscv_vfncvt_f_f_w_f16mf2(a, vl)
MB_CF16_KB_TILE(m4, f32m4, f16m2, float32m4, float16m2, MB_CF16_KB_NAR4)
MB_CF16_KB_TILE(m2, f32m2, f16m1, float32m2, float16m1, MB_CF16_KB_NAR2)
MB_CF16_KB_TILE(m1, f32m1, f16mf2, float32m1, float16mf2, MB_CF16_KB_NAR1)

/* G pixel chunks share each IC block (idle-opt, 2026-12-02): every output-channel tile runs on the G chunks back to back,
 * so its weight rows come from L1 for chunks 2..G instead of being streamed again (1280->512 @14^2 streams the 1.3 MB
 * weight matrix once per chunk, 7 times). Per output the operations and their order are unchanged. K1 hart bench (c7):
 * 1280->512 @14^2 G 2 / KB 128 -7.7 %, G 4 -7.4 % (the packed input of more chunks no longer fits L1 with KB >= 128 and
 * smaller KB doubles the partial traffic); weights that fit the L2 gain nothing (512->256, 576->96, 96->512: -2..+8 %).
 * -DMB_CF16_KB_G=n forces n for every call (bench). */
MB_CF16_KB_ATTR static int mb_cf16_kb1x1(const _Float16 *input, const _Float16 *weight, const _Float16 *bias, _Float16 *output,
                                         int N, int IC, int OC, size_t P, int KB, int pfw, int G)
{
    const size_t XS = __riscv_vsetvlmax_e32m4(), V2 = __riscv_vsetvlmax_e32m2(), V1 = __riscv_vsetvlmax_e32m1();
#ifdef MB_CF16_KB_G
    G = MB_CF16_KB_G;
#endif
    if (G < 1) G = 1;
    if (G > 64) G = 64;
    if ((size_t)G * XS > P) G = (int)((P + XS - 1) / XS);
    if (KB > IC) KB = IC;
    const int nkb = (IC + KB - 1) / KB;
    void *mem = malloc((size_t)G * KB * XS * sizeof(_Float16) + (nkb > 1 ? (size_t)G * OC * XS * sizeof(float) : 0) + 64);
    if (!mem) return 0;
    _Float16 *xs = (_Float16 *)(((uintptr_t)mem + 63) & ~(uintptr_t)63);
    float *pb = (float *)(xs + (size_t)G * KB * XS);
    for (int n = 0; n < N; n++) {
        const _Float16 *in = input + (size_t)n * IC * P;
        _Float16 *out = output + (size_t)n * OC * P;
        for (size_t pg = 0; pg < P; pg += (size_t)G * XS) {
            size_t vls[64]; int ng = 0;
            for (size_t p0 = pg; p0 < P && ng < G; p0 += XS) vls[ng++] = __riscv_vsetvl_e32m4(P - p0);
            for (int kb0 = 0; kb0 < IC; kb0 += KB) {
                const int nk = IC - kb0 < KB ? IC - kb0 : KB, first = kb0 == 0, last = kb0 + nk == IC;
                for (int c = 0; c < ng; c++) {
                    const size_t p0 = pg + (size_t)c * XS, vl = vls[c];
                    const size_t pn = p0 + vl;                 /* next chunk (pfw bit 1: prefetch its rows of this block) */
                    _Float16 *xc = xs + (size_t)c * KB * XS;
                    for (int k = 0; k < nk; k++) {
                        if (k + 4 < nk) __builtin_prefetch(in + (size_t)(kb0 + k + 4) * P + p0, 0, 3);
                        if ((pfw & 2) && pn < P) __builtin_prefetch(in + (size_t)(kb0 + k) * P + pn, 0, 3);
                        __riscv_vse16_v_f16m2(xc + (size_t)k * XS, __riscv_vle16_v_f16m2(in + (size_t)(kb0 + k) * P + p0, vl), vl);
                    }
                }
                for (int oc0 = 0; oc0 < OC; oc0 += 6) {
                    const int noc = OC - oc0 < 6 ? OC - oc0 : 6;
                    if ((pfw & 1) && oc0 + 6 < OC) {
                        const int ne = oc0 + 12 < OC ? oc0 + 12 : OC;
                        for (int cc = oc0 + 6; cc < ne; cc++)
                            for (int l = 0; l < nk; l += 32) __builtin_prefetch(weight + (size_t)cc * IC + kb0 + l, 0, 3);
                    }
                    const _Float16 *w = weight + (size_t)oc0 * IC + kb0, *b = bias ? bias + oc0 : NULL;
                    for (int c = 0; c < ng; c++) {
                        const size_t p0 = pg + (size_t)c * XS, vl = vls[c];
                        float *pc = pb + (size_t)c * OC * XS;
                        const float *pin = first ? NULL : pc + (size_t)oc0 * XS;
                        float *pout = last ? NULL : pc + (size_t)oc0 * XS;
                        _Float16 *op = last ? out + (size_t)oc0 * P + p0 : NULL;
                        const _Float16 *xc = xs + (size_t)c * KB * XS;
                        if (vl > V2) mb_cf16_kb_t6_m4(xc, XS, w, (size_t)IC, nk, noc, vl, b, pin, pout, op, P);
                        else if (vl > V1) mb_cf16_kb_t6_m2(xc, XS, w, (size_t)IC, nk, noc, vl, b, pin, pout, op, P);
                        else mb_cf16_kb_t6_m1(xc, XS, w, (size_t)IC, nk, noc, vl, b, pin, pout, op, P);
                    }
                }
            }
        }
    }
    free(mem);
    return 1;
}
#endif

#if defined(MB_CF16_OCVEC) || !defined(MB_CF16_NOKB)
#ifndef MB_CF16_OCV_MINIC
#define MB_CF16_OCV_MINIC 512
#endif
/* Shape rule (hart benches c6bench, every FastDepth fp16 1x1, all byte-identical; K1 X60 / K3 X100 / K3 A100):
 * 1280->512 @14^2 -57 / -8 / -24 %, 576->96 @14^2 -47 / -5 / -22 %, 96->512 @14^2 -11 / -3 / -26 %, 512->256 @28^2
 * -1 / -3 / -23 %. Not taken: 7 x 7 planes (K1 960->320 +1..+11 %), IC <= 32 (K1 +3..+33 %), and planes above 28 x 28
 * (256->128 @56^2 -12 / +5 / -20 %, 128->64 @112^2 -4 / +12 / -8 %: the X100 loses there). Planes up to 112 x 112 are
 * taken on every core except the X100 (MB_CORE_X100, set by the rvv_k3 / ime_k3_x100 backends; idle-opt 2026-12-02). */
/* weights larger than the X60's 512 KB L2: two pixel chunks per IC block of 128 rows (K1 only; no K3 measurement) */
#ifndef MB_CF16_KB_BIG
#if !defined(MB_CORE_X100) && (!defined(__riscv_v_min_vlen) || __riscv_v_min_vlen < 1024)
#define MB_CF16_KB_BIG(IC, OC) ((size_t)(IC) * (size_t)(OC) * sizeof(_Float16) > 512u * 1024u)
#else
#define MB_CF16_KB_BIG(IC, OC) 0
#endif
#endif
#ifndef MB_CF16_KB_RULE
#ifdef MB_CORE_X100
#define MB_CF16_KB_RULE(IC, OC, P) ((IC) >= 96 && (P) >= 196 && (P) <= 784 && (OC) >= 6)
#else
#define MB_CF16_KB_RULE(IC, OC, P) ((IC) >= 96 && (P) >= 196 && (P) <= 12544 && (OC) >= 6)
#endif
#endif
void kernel_conv2d_f16(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int N, int IC, int IH, int IW, int OC,
                       int KH, int KW, int SH, int SW, int PH, int PW,
                       int DH, int DW)
{
    const size_t out_plane = (size_t)((IH + 2 * PH - DH * (KH - 1) - 1) / SH + 1) * (size_t)((IW + 2 * PW - DW * (KW - 1) - 1) / SW + 1);
    const int is1x1 = KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0 && IH > 0 && IW > 0;
#ifdef MB_CF16_OCVEC
    if (is1x1 && IC >= MB_CF16_OCV_MINIC && out_plane <= 1024) {   /* deep small-plane 1x1 (idle-opt K1 bench c2.log) */
        const _Float16 *wp = mb_cf16_ocvec_weights(weight, IC, OC);
        if (wp) {
            for (int n = 0; n < N; n++)
                mb_cf16_ocvec1x1(input + (size_t)n * IC * IH * IW, wp, bias, output + (size_t)n * OC * out_plane, IC, OC, out_plane);
            return;
        }
    }
#endif
#ifndef MB_CF16_NOKB
    if (is1x1 && MB_CF16_KB_RULE(IC, OC, out_plane) &&
        mb_cf16_kb1x1(input, weight, bias, output, N, IC, OC, out_plane, MB_CF16_KB_BIG(IC, OC) ? 128 : MB_CF16_KB_SZ, 1,
                      MB_CF16_KB_BIG(IC, OC) ? 2 : 1))
        return;
#endif
    mb_cf16_body(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW, DH, DW);
}
#endif
