/* dwbench.c (idle-opt K1): fp16 depthwise KxK stride-1 "same" (FastDepth shapes) - deployed ow_vec vs a row-sliding
 * variant: each input row segment is loaded once per kw and feeds the K output rows that use it (ring of K fp32
 * accumulators, e32m4). Per output the taps still arrive in (kh, kw) order from the bias: bit-exact by construction;
 * outputs compared byte for byte with the deployed kernel.   dwbench CPU ITERS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <riscv_vector.h>
#include "rvv_f16_depthwise_conv2d_f16_ow_vec.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static inline vbool8_t dw_mask(int c0, int kw, int P, int W, size_t vl)
{
    const vuint32m4_t lane = __riscv_vid_v_u32m4(vl);
    const int lo = P - kw - c0, hi = W + P - kw - c0;            /* valid lanes: lo <= lane < hi */
    return __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u32m4_b8(lane, lo < 0 ? 0u : (unsigned)lo, vl),
                               __riscv_vmsltu_vx_u32m4_b8(lane, hi < 0 ? 0u : (unsigned)hi, vl), vl);
}
/* K = 5 or 3, pad K / 2, stride 1, OH = IH, OW = IW; 5 output rows per group (accumulators a0..a4, e32m4) */
#define DWACC(I, AI) do { const int o = o0 + (I), kh = r - o + P; \
    if (kh >= 0 && kh < K && o < H) { const _Float16 wt = wc[kh * K + kw]; \
        AI = full ? __riscv_vfwmacc_vf_f32m4(AI, wt, xv, vl) : __riscv_vfwmacc_vf_f32m4_mu(mk, AI, wt, xv, vl); } } while (0)
#define DWST(I, AI) do { if (o0 + (I) < H) __riscv_vse16_v_f16m2(y + (size_t)(o0 + (I)) * W + c0, __riscv_vfncvt_f_f_w_f16m2(AI, vl), vl); } while (0)
static void dw_slide(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W, int K)
{
    const int P = K / 2;
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * H * W, *wc = w + (size_t)c * K * K;
        _Float16 *y = out + (size_t)c * H * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        for (int c0 = 0; c0 < W;) {
            const size_t vl = __riscv_vsetvl_e32m4(W - c0);
            for (int o0 = 0; o0 < H; o0 += 5) {
                vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0;
                const int r0 = o0 - P < 0 ? 0 : o0 - P, r1 = o0 + 4 + P < H - 1 ? o0 + 4 + P : H - 1;
                for (int r = r0; r <= r1; r++) {
                    const _Float16 *xr = x + (size_t)r * W + c0;
                    for (int kw = 0; kw < K; kw++) {
                        const int full = c0 + kw - P >= 0 && c0 + (int)vl + kw - P <= W;
                        vbool8_t mk = full ? __riscv_vmset_m_b8(vl) : dw_mask(c0, kw, P, W, vl);
                        vfloat16m2_t xv = full ? __riscv_vle16_v_f16m2(xr + kw - P, vl) : __riscv_vle16_v_f16m2_m(mk, xr + kw - P, vl);
                        DWACC(0, a0); DWACC(1, a1); DWACC(2, a2); DWACC(3, a3); DWACC(4, a4);
                    }
                }
                DWST(0, a0); DWST(1, a1); DWST(2, a2); DWST(3, a3); DWST(4, a4);
            }
            c0 += (int)vl;
        }
    }
}

typedef struct { int C, H, K; } shp;
int main(int argc, char **argv)
{
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    shp S[] = {{64, 224, 5}, {128, 112, 5}, {256, 56, 5}, {512, 28, 5}, {32, 112, 3}, {64, 112, 3}, {128, 56, 3}};
    for (int si = 0; si < 7; si++) {
        const int C = S[si].C, H = S[si].H, K = S[si].K; const size_t P = (size_t)H * H;
        _Float16 *x = aligned_alloc(64, C * P * 2 + 64), *w = aligned_alloc(64, (size_t)C * K * K * 2 + 64), *b = aligned_alloc(64, C * 2 + 64);
        _Float16 *y0 = aligned_alloc(64, C * P * 2 + 64), *y1 = aligned_alloc(64, C * P * 2 + 64);
        uint32_t r = 777;
        for (size_t i = 0; i < C * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)C * K * K; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 2000.0f); }
        for (int i = 0; i < C; i++) b[i] = (_Float16)(i * 0.01f - 0.3f);
        const double mac = (double)C * P * K * K;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_depthwise_conv2d_f16(x, w, b, y0, 1, C, H, H, C, K, K, 1, 1, K / 2, K / 2); t = now() - t; if (t < best) best = t; }
        printf("SHAPE C %d HW %d K %d: deployed %.3f ms (%.2f GMAC/s)\n", C, H, K, best * 1e3, mac / best * 1e-9);
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0, C * P * 2); double t = now(); dw_slide(x, w, b, y1, C, H, H, K); t = now() - t; if (t < best) best = t; }
        printf("   slide: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
        free(x); free(w); free(b); free(y0); free(y1);
    }
    return 0;
}
