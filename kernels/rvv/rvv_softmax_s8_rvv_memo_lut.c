/* source: curated */
/* algorithm: rvv_memo_lut */
/* accuracy_class: bit_exact */
/* origin: hw-suite fs-moonshine (2026-12-04), from rvv_cached_exp. The reference's exp argument is
 *         ((float)x - (float)shift) * scale_in with x, shift int8 and x <= shift, so it takes at most 256 distinct
 *         values per call: d = shift - x in [0, 255], and (float)x - (float)shift == -(float)d exactly (integers
 *         below 2^24). So expf is evaluated ONCE per distinct d per call (a 256-entry table, the same expression the
 *         reference evaluates, so the same float), and every element GATHERS its value (vluxei32). Then exactly as
 *         rvv_cached_exp: the denominator is the reference's own sequential scalar sum over the row in index order,
 *         the two divides stay two divides, roundf is frm=RMM, clamp, narrow.
 *
 *   WHEN IT IS NOT WORTH IT. The table costs 256 expf (~36 k cycles) per call. Below MB_SOFTMAX_LUT_MIN elements per
 *   call (the decoder's one-query self-attention: 8 heads x <= 12 keys) the per-element expf of rvv_cached_exp is
 *   cheaper, so that path is kept verbatim for small calls.
 *
 *   THE TABLE IS A STACK ARRAY (1 KB): modelblaster_pool runs one worker per hart in one address space.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

#ifndef MB_SOFTMAX_MAX_K
#define MB_SOFTMAX_MAX_K 1024
#endif
#ifndef MB_SOFTMAX_LUT_MIN
#define MB_SOFTMAX_LUT_MIN 512
#endif

#ifndef MB_RVV_FRM_HELPERS_
#define MB_RVV_FRM_HELPERS_
#define MB_FRM_RNE 0
#define MB_FRM_RMM 4

static inline unsigned mb_frm_read(void)
{
    unsigned r;
    __asm__ volatile("frrm %0" : "=r"(r));
    return r;
}

static inline void mb_frm_write(unsigned mode)
{
    __asm__ volatile("fsrm %0" :: "r"(mode));
}
#endif /* MB_RVV_FRM_HELPERS_ */

void kernel_softmax_s8(const int8_t *input, int8_t *output, int M, int K,
                       float scale_in, float scale_out)
{
    const unsigned frm_saved = mb_frm_read();
    const int use_lut = ((long)M * (long)K >= MB_SOFTMAX_LUT_MIN) && K <= MB_SOFTMAX_MAX_K;
    float lut[256];
    if (use_lut)
        for (int d = 0; d < 256; d++)
            lut[d] = expf(((float)0 - (float)d) * scale_in);   /* == ((float)x - (float)shift) * scale_in, x = shift - d */

    for (int m = 0; m < M; m++) {
        const int8_t *row_in  = input  + (size_t)m * (size_t)K;
        int8_t       *row_out = output + (size_t)m * (size_t)K;

        if (K <= 0) continue;

        if (K > MB_SOFTMAX_MAX_K) {
            /* Reference loop, verbatim. */
            int8_t shift = row_in[0];
            for (int k = 1; k < K; k++)
                if (row_in[k] > shift) shift = row_in[k];
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += expf(((float)row_in[k] - (float)shift) * scale_in);
            for (int k = 0; k < K; k++) {
                float e = expf(((float)row_in[k] - (float)shift) * scale_in);
                float p = e / sum;
                int32_t v = (int32_t)roundf(p / scale_out);
                if (v < -128) v = -128;
                if (v >  127) v =  127;
                row_out[k] = (int8_t)v;
            }
            continue;
        }

        /* ---- row maximum, vectorised. Order-independent, so exact. ------- */
        int8_t shift = row_in[0];
        {
            vint8m1_t vmax = __riscv_vmv_v_x_i8m1(shift, __riscv_vsetvlmax_e8m1());
            int k = 0;
            while (k < K) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(K - k));
                vint8m1_t v = __riscv_vle8_v_i8m1(row_in + k, vl);
                vmax = __riscv_vmax_vv_i8m1(vmax, v, vl);
                k += (int)vl;
            }
            size_t vlm = __riscv_vsetvlmax_e8m1();
            vint8m1_t red = __riscv_vmv_v_x_i8m1(row_in[0], 1);
            red = __riscv_vredmax_vs_i8m1_i8m1(vmax, red, vlm);
            shift = __riscv_vmv_x_s_i8m1_i8(red);
        }

        float ebuf[MB_SOFTMAX_MAX_K];
        float sum = 0.0f;
        if (use_lut) {
            /* ---- gather exp(-d * scale_in), d = shift - x, from the table ---- */
            int k = 0;
            while (k < K) {
                const size_t n_elem = (size_t)(K - k);
                size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
                vint8m1_t vx = __riscv_vle8_v_i8m1(row_in + k, vl8);
                size_t vl = __riscv_vsetvl_e32m4(n_elem < vl8 ? n_elem : vl8);
                vint32m4_t vx32 = __riscv_vsext_vf4_i32m4(vx, vl);
                vint32m4_t vd = __riscv_vrsub_vx_i32m4(vx32, (int32_t)shift, vl);          /* shift - x, 0..255 */
                vuint32m4_t off = __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(vd), 2, vl);
                vfloat32m4_t ve = __riscv_vluxei32_v_f32m4(lut, off, vl);
                __riscv_vse32_v_f32m4(ebuf + k, ve, vl);
                k += (int)vl;
            }
            for (int kk = 0; kk < K; kk++)       /* the reference's own sequential sum order */
                sum += ebuf[kk];
        } else {
            for (int k = 0; k < K; k++) {
                ebuf[k] = expf(((float)row_in[k] - (float)shift) * scale_in);
                sum += ebuf[k];
            }
        }

        /* ---- requantize, vectorised over the cached exponentials --------- */
        int k = 0;
        while (k < K) {
            const size_t n_elem = (size_t)(K - k);
            size_t vl = __riscv_vsetvl_e32m4(n_elem);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(ebuf + k, vl);
            vfloat32m4_t vp = __riscv_vfdiv_vf_f32m4(ve, sum, vl);
            vfloat32m4_t vq = __riscv_vfdiv_vf_f32m4(vp, scale_out, vl);

            mb_frm_write(MB_FRM_RMM);
            vint32m4_t vi = __riscv_vfcvt_x_f_v_i32m4(vq, vl);
            mb_frm_write(frm_saved);

            vi = __riscv_vmax_vx_i32m4(vi, -128, vl);
            vi = __riscv_vmin_vx_i32m4(vi, 127, vl);

            size_t vl16 = __riscv_vsetvl_e16m2(n_elem);
            vint16m2_t vi16 = __riscv_vncvt_x_x_w_i16m2(vi, vl16);
            size_t vl8 = __riscv_vsetvl_e8m1(n_elem);
            vint8m1_t vi8 = __riscv_vncvt_x_x_w_i8m1(vi16, vl8);
            __riscv_vse8_v_i8m1(row_out + k, vi8, vl8);

            k += (int)vl;
        }
    }
}
