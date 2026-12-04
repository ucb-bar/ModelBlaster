/* source: curated */
/* algorithm: nvec_exact */
/* accuracy_class: bit_exact */
/* origin: hw-suite fs-nets (2026-12-04). RVV fp16 linear vectorised over OUTPUT features n, fp32 accumulators:
 *   acc[n] = bias[n] (or 0); for k in 0..K-1 (the reference's sequential order): acc[n] += (float)in[m,k] * (float)w[n,k]
 *   via vfwmacc.vf (fp16 x fp16 product is exact in fp32, so the fused multiply-add equals the reference's mul + add),
 *   then one RNE narrowing to fp16 = the reference's (_Float16)acc. Bit-exact with reference_impl.
 * Why: the curated `narrow` (fp16 accumulation, vfredusum) and `widening` (vfredusum) kernels use unordered
 *   reductions; on the FireSim Saturn V256D128 bitstream the `narrow` / `direct`-pool pair gave a whole-network
 *   VERIFY of max_abs 0.92 on LR-ASPP-S where Spike gave 0.0078 (hw-suite fs-nets, runs/prof/*f16m_E_v1), so the
 *   reduction-order drift is not even Spike-reproducible. Weights are [N, K] row-major: the column w[:, k] is a
 *   strided load (stride K * 2 bytes). Best for small K (LR-ASPP head resize: M 7, K 60, N 920). */

#ifndef MB_LIN_NVEC_SIMPLE
/* hw-suite fs-nets v2 (2026-12-04): the column of w for 8 consecutive k is ONE strided segment load (vlsseg8e16, stride
 * K: each lane reads 16 contiguous bytes of its row) instead of 8 element-strided vlse16 (~10 cycles / element on the
 * FireSim Saturn: M 7 K 60 N 920 took 5.07 ms), and every loaded column serves up to 8 rows m (8 fp32 accumulators).
 * Per output: acc = bias, then k in order, vfwmacc (exact product + one fp32 rounding): bit-exact as before.
 * -DMB_LIN_NVEC_SIMPLE = the previous loop. */
#define MB_LNV_ACC(I) vfloat32m2_t a##I = bv;
#define MB_LNV_F(T, F) do { const vfloat16m1_t x_ = __riscv_vget_v_f16m1x8_f16m1(T, F); const _Float16 *ip_ = in + k + (F); \
    a0 = __riscv_vfwmacc_vf_f32m2(a0, ip_[0], x_, vl); if (mt > 1) a1 = __riscv_vfwmacc_vf_f32m2(a1, ip_[K], x_, vl); \
    if (mt > 2) a2 = __riscv_vfwmacc_vf_f32m2(a2, ip_[2 * K], x_, vl); if (mt > 3) a3 = __riscv_vfwmacc_vf_f32m2(a3, ip_[3 * K], x_, vl); \
    if (mt > 4) a4 = __riscv_vfwmacc_vf_f32m2(a4, ip_[4 * K], x_, vl); if (mt > 5) a5 = __riscv_vfwmacc_vf_f32m2(a5, ip_[5 * K], x_, vl); \
    if (mt > 6) a6 = __riscv_vfwmacc_vf_f32m2(a6, ip_[6 * K], x_, vl); if (mt > 7) a7 = __riscv_vfwmacc_vf_f32m2(a7, ip_[7 * K], x_, vl); } while (0)
void kernel_linear_f16(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int M, int K, int N) {
    const ptrdiff_t wstride = (ptrdiff_t)K * (ptrdiff_t)sizeof(_Float16);
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mt = M - m0 < 8 ? M - m0 : 8;
        const _Float16 *in = input + (size_t)m0 * K;
        size_t vl;
        for (int n0 = 0; n0 < N; n0 += (int)vl) {
            vl = __riscv_vsetvl_e16m1(N - n0);
            const vfloat32m2_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(bias + n0, vl), vl)
                                         : __riscv_vfmv_v_f_f32m2(0.0f, vl);
            MB_LNV_ACC(0) MB_LNV_ACC(1) MB_LNV_ACC(2) MB_LNV_ACC(3) MB_LNV_ACC(4) MB_LNV_ACC(5) MB_LNV_ACC(6) MB_LNV_ACC(7)
            const _Float16 *wp = weight + (size_t)n0 * K;
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const vfloat16m1x8_t t = __riscv_vlsseg8e16_v_f16m1x8(wp + k, wstride, vl);
                MB_LNV_F(t, 0); MB_LNV_F(t, 1); MB_LNV_F(t, 2); MB_LNV_F(t, 3);
                MB_LNV_F(t, 4); MB_LNV_F(t, 5); MB_LNV_F(t, 6); MB_LNV_F(t, 7);
            }
            for (; k < K; k++) {
                const vfloat16m1_t x_ = __riscv_vlse16_v_f16m1(wp + k, wstride, vl);
                const _Float16 *ip_ = in + k;
                a0 = __riscv_vfwmacc_vf_f32m2(a0, ip_[0], x_, vl); if (mt > 1) a1 = __riscv_vfwmacc_vf_f32m2(a1, ip_[K], x_, vl);
                if (mt > 2) a2 = __riscv_vfwmacc_vf_f32m2(a2, ip_[2 * K], x_, vl); if (mt > 3) a3 = __riscv_vfwmacc_vf_f32m2(a3, ip_[3 * K], x_, vl);
                if (mt > 4) a4 = __riscv_vfwmacc_vf_f32m2(a4, ip_[4 * K], x_, vl); if (mt > 5) a5 = __riscv_vfwmacc_vf_f32m2(a5, ip_[5 * K], x_, vl);
                if (mt > 6) a6 = __riscv_vfwmacc_vf_f32m2(a6, ip_[6 * K], x_, vl); if (mt > 7) a7 = __riscv_vfwmacc_vf_f32m2(a7, ip_[7 * K], x_, vl);
            }
            _Float16 *op = output + (size_t)m0 * N + n0;
            __riscv_vse16_v_f16m1(op, __riscv_vfncvt_f_f_w_f16m1(a0, vl), vl);
            if (mt > 1) __riscv_vse16_v_f16m1(op + N, __riscv_vfncvt_f_f_w_f16m1(a1, vl), vl);
            if (mt > 2) __riscv_vse16_v_f16m1(op + 2 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a2, vl), vl);
            if (mt > 3) __riscv_vse16_v_f16m1(op + 3 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a3, vl), vl);
            if (mt > 4) __riscv_vse16_v_f16m1(op + 4 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a4, vl), vl);
            if (mt > 5) __riscv_vse16_v_f16m1(op + 5 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a5, vl), vl);
            if (mt > 6) __riscv_vse16_v_f16m1(op + 6 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a6, vl), vl);
            if (mt > 7) __riscv_vse16_v_f16m1(op + 7 * (size_t)N, __riscv_vfncvt_f_f_w_f16m1(a7, vl), vl);
        }
    }
}
#else
void kernel_linear_f16(const _Float16 *input, const _Float16 *weight,
                       const _Float16 *bias, _Float16 *output,
                       int M, int K, int N) {
    const ptrdiff_t wstride = (ptrdiff_t)K * (ptrdiff_t)sizeof(_Float16);
    for (int m = 0; m < M; m++) {
        const _Float16 *in = input + (size_t)m * K;
        size_t vl;
        for (int n0 = 0; n0 < N; n0 += (int)vl) {
            vl = __riscv_vsetvl_e16m2(N - n0);
            vfloat32m4_t acc;
            if (bias) {
                vfloat16m2_t b = __riscv_vle16_v_f16m2(bias + n0, vl);
                acc = __riscv_vfwcvt_f_f_v_f32m4(b, vl);
            } else {
                acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            }
            const _Float16 *wp = weight + (size_t)n0 * K;
            for (int k = 0; k < K; k++) {
                vfloat16m2_t w = __riscv_vlse16_v_f16m2(wp + k, wstride, vl);
                acc = __riscv_vfwmacc_vf_f32m4(acc, in[k], w, vl);
            }
            __riscv_vse16_v_f16m2(output + (size_t)m * N + n0, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
        }
    }
}
#endif
