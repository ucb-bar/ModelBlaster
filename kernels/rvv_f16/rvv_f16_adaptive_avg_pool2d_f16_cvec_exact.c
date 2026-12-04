/* source: curated */
/* algorithm: cvec_exact */
/* accuracy_class: bit_exact */
/* origin: hw-suite fs-nets (2026-12-04). RVV adaptive_avg_pool2d_f16 for the GLOBAL pool (OH = OW = 1), vectorised over
 *   channels: acc[c] = 0; for i in 0..IH*IW-1 (the reference's row-major order): acc[c] += (float)x[c, i] (vfwadd.wv:
 *   fp32 + widened fp16, one fp32 rounding per add as the scalar loop), then acc / cnt in fp32 (vfdiv, IEEE) and one RNE
 *   narrowing to fp16 = (_Float16)(sum / (float)cnt). Bit-exact with reference_impl. Channel c's plane is strided by
 *   IH*IW elements (vlse16). Any other output size takes the reference loop. Replaces `direct` (vfwredusum, unordered;
 *   see rvv_f16_linear_f16_nvec_exact.c for the FireSim Saturn discrepancy). */

void kernel_adaptive_avg_pool2d_f16(const _Float16 *input, _Float16 *output,
                                    int N, int C, int IH, int IW,
                                    int OH, int OW) {
    if (OH == 1 && OW == 1) {
        const int HW = IH * IW;
        const ptrdiff_t cstride = (ptrdiff_t)HW * (ptrdiff_t)sizeof(_Float16);
        const float cnt = (float)(HW > 0 ? HW : 1);
        for (int n = 0; n < N; n++) {
            size_t vl;
            for (int c0 = 0; c0 < C; c0 += (int)vl) {
                vl = __riscv_vsetvl_e16m2(C - c0);
                const _Float16 *base = input + ((size_t)n * C + c0) * HW;
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                int i = 0;
#ifndef MB_POOL_CVEC_SIMPLE
                /* hw-suite fs-nets v2: 8 consecutive elements of each channel's plane per strided SEGMENT load (vlsseg8e16:
                 * each lane reads 16 contiguous bytes) instead of 8 element-strided vlse16 (~10 cycles / element on the
                 * FireSim Saturn); the 8 adds stay in the reference's order. -DMB_POOL_CVEC_SIMPLE = the previous loop. */
                for (; i + 8 <= HW; i += 8) {
                    const vfloat16m2x4_t t0 = __riscv_vlsseg4e16_v_f16m2x4(base + i, cstride, vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t0, 0), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t0, 1), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t0, 2), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t0, 3), vl);
                    const vfloat16m2x4_t t1 = __riscv_vlsseg4e16_v_f16m2x4(base + i + 4, cstride, vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t1, 0), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t1, 1), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t1, 2), vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, __riscv_vget_v_f16m2x4_f16m2(t1, 3), vl);
                }
#endif
                for (; i < HW; i++) {
                    vfloat16m2_t x = __riscv_vlse16_v_f16m2(base + i, cstride, vl);
                    acc = __riscv_vfwadd_wv_f32m4(acc, x, vl);
                }
                acc = __riscv_vfdiv_vf_f32m4(acc, cnt, vl);
                __riscv_vse16_v_f16m2(output + (size_t)n * C + c0, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
            }
        }
        return;
    }
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int oh = 0; oh < OH; oh++) {
                int h_start = (oh * IH) / OH;
                int h_end   = ((oh + 1) * IH + OH - 1) / OH;
                for (int ow = 0; ow < OW; ow++) {
                    int w_start = (ow * IW) / OW;
                    int w_end   = ((ow + 1) * IW + OW - 1) / OW;
                    float sum = 0.0f;
                    int cnt = 0;
                    for (int h = h_start; h < h_end; h++) {
                        for (int w = w_start; w < w_end; w++) {
                            sum += (float)input[((n*C + c)*IH + h)*IW + w];
                            cnt++;
                        }
                    }
                    output[((n*C + c)*OH + oh)*OW + ow] =
                        (_Float16)(sum / (float)(cnt > 0 ? cnt : 1));
                }
            }
        }
    }
}
