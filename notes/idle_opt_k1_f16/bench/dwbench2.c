/* dwbench2.c (idle-opt K1, 2026-12-02 session 3): fp16 depthwise 5x5 stride-1 "same", OW > 32 (FastDepth dec*.0).
 * deployed = mb_dw5_slide (row sliding, scalar weight loads + per-output tap checks in the loop) vs
 * unroll   = the same row sliding with the 25 weights in FP registers and the 9-row x 5-kw x 5-output pattern fully
 *            unrolled for interior row groups (no scalar loads, no tap checks); column-edge chunks use the same body
 *            with two lane masks (kw 0/1 left, kw 3/4 right); boundary row groups fall back to the deployed body.
 * Per output the taps still arrive in (kh, kw) order from the bias; skipped taps are skipped (masked, undisturbed):
 * bit-exact by construction; outputs compared byte for byte with the deployed kernel.   dwbench2 CPU ITERS */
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

/* MODE bit 0: left chunk (kw 0, 1 partial: masks mk0, mk1); bit 1: right chunk (kw 3, 4 partial: mk3, mk4).
 * Rows R in [rlo, rhi] of the 9 (input row o0 - 2 + R) exist; the others are skipped like the reference's out-of-range taps. */
#define U_MASKED(kw) (((MODE & 1) && (kw) < 2) || ((MODE & 2) && (kw) > 2))
#define U_MK(kw) ((kw) == 0 ? mk0 : (kw) == 1 ? mk1 : (kw) == 3 ? mk3 : mk4)
#define NOSCHED __attribute__((optimize("O3", "no-schedule-insns")))
static inline __attribute__((always_inline)) NOSCHED void
dw5u_group(const int MODE, const _Float16 *xr0, const int W, const _Float16 *wr, const float b, _Float16 *y0, const size_t vl,
           const vbool8_t mk0, const vbool8_t mk1, const vbool8_t mk3, const vbool8_t mk4, const int rlo, const int rhi, const int nout)
{
    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(b, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0;
#define U_LD(R_, kw_) (U_MASKED(kw_) ? __riscv_vle16_v_f16m2_m(U_MK(kw_), xr0 + (ptrdiff_t)(R_) * W + (kw_) - 2, vl) \
                                     : __riscv_vle16_v_f16m2(xr0 + (ptrdiff_t)(R_) * W + (kw_) - 2, vl))
#pragma GCC unroll 9
    for (int R = 0; R < 9; R++) {
        if (R < rlo || R > rhi) continue;
        vfloat16m2_t xv = U_LD(R, 0), xn = xv;
#pragma GCC unroll 5
        for (int kw = 0; kw < 5; kw++) {
            if (MODE & 8) { if (kw < 4) xn = U_LD(R, kw + 1); }
            else if (!(MODE & 4) && kw > 0) xv = U_LD(R, kw);
#define U_ACC(I, AI) do { const int kh = R - (I); if (kh >= 0 && kh <= 4) { \
                if (U_MASKED(kw)) AI = __riscv_vfwmacc_vf_f32m4_mu(U_MK(kw), AI, wr[kh * 5 + kw], xv, vl); \
                else AI = __riscv_vfwmacc_vf_f32m4(AI, wr[kh * 5 + kw], xv, vl); } } while (0)
            U_ACC(0, a0); U_ACC(1, a1); U_ACC(2, a2); U_ACC(3, a3); U_ACC(4, a4);
            if (MODE & 8) xv = xn;
        }
    }
    __riscv_vse16_v_f16m2(y0, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
    if (nout > 1) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)W, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
    if (nout > 2) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)2 * W, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
    if (nout > 3) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)3 * W, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
    if (nout > 4) __riscv_vse16_v_f16m2(y0 + (ptrdiff_t)4 * W, __riscv_vfncvt_f_f_w_f16m2(a4, vl), vl);
}

/* variant 1: e32m4, 5 output rows per group (9 input rows) */
static inline __attribute__((always_inline)) NOSCHED void dw5_unroll_t(const int X, const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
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
                case 0: dw5u_group(0 | X, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 1: dw5u_group(1 | X, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 2: dw5u_group(2 | X, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                default: dw5u_group(3 | X, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                }
            }
            c0 += (int)vl;
        }
    }
}

__attribute__((noinline)) NOSCHED static void dw5_unroll(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_unroll_t(0, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_unroll_pipe(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_unroll_t(8, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_unroll_diag(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_unroll_t(4, in, w, bias, out, C, H, W); }

/* variant 2: e32m8 (64 lanes), 3 output rows per group (7 input rows) */
static inline __attribute__((always_inline)) NOSCHED void
dw5v_group(const int MODE, const _Float16 *xr0, const int W, const _Float16 *wr, const float b, _Float16 *y0, const size_t vl,
           const vbool4_t mk0, const vbool4_t mk1, const vbool4_t mk3, const vbool4_t mk4, const int rlo, const int rhi, const int nout)
{
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(b, vl), a1 = a0, a2 = a0;
#pragma GCC unroll 7
    for (int R = 0; R < 7; R++) {
        if (R < rlo || R > rhi) continue;
        const _Float16 *xr = xr0 + (ptrdiff_t)R * W;
#pragma GCC unroll 5
        for (int kw = 0; kw < 5; kw++) {
            vfloat16m4_t xv;
            if (U_MASKED(kw)) xv = __riscv_vle16_v_f16m4_m(U_MK(kw), xr + kw - 2, vl);
            else xv = __riscv_vle16_v_f16m4(xr + kw - 2, vl);
#define V_ACC(I, AI) do { const int kh = R - (I); if (kh >= 0 && kh <= 4) { \
                if (U_MASKED(kw)) AI = __riscv_vfwmacc_vf_f32m8_mu(U_MK(kw), AI, wr[kh * 5 + kw], xv, vl); \
                else AI = __riscv_vfwmacc_vf_f32m8(AI, wr[kh * 5 + kw], xv, vl); } } while (0)
            V_ACC(0, a0); V_ACC(1, a1); V_ACC(2, a2);
        }
    }
    __riscv_vse16_v_f16m4(y0, __riscv_vfncvt_f_f_w_f16m4(a0, vl), vl);
    if (nout > 1) __riscv_vse16_v_f16m4(y0 + (ptrdiff_t)W, __riscv_vfncvt_f_f_w_f16m4(a1, vl), vl);
    if (nout > 2) __riscv_vse16_v_f16m4(y0 + (ptrdiff_t)2 * W, __riscv_vfncvt_f_f_w_f16m4(a2, vl), vl);
}
static inline vbool4_t dw5_mask8(int c0, int kw, int W, size_t vl)
{
    const vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
    const int lo = 2 - kw - c0, hi = W + 2 - kw - c0;
    return __riscv_vmand_mm_b4(__riscv_vmsgeu_vx_u32m8_b4(lane, lo < 0 ? 0u : (unsigned)lo, vl),
                               __riscv_vmsltu_vx_u32m8_b4(lane, hi < 0 ? 0u : (unsigned)hi, vl), vl);
}
__attribute__((noinline)) NOSCHED static void dw5_unroll8(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
{
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * H * W, *wc = w + (size_t)c * 25;
        _Float16 *y = out + (size_t)c * H * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 wr[25];
#pragma GCC unroll 25
        for (int k = 0; k < 25; k++) wr[k] = wc[k];
        for (int c0 = 0; c0 < W;) {
            const size_t vl = __riscv_vsetvl_e32m8(W - c0);
            const int mode = (c0 - 2 < 0) | ((c0 + (int)vl + 2 > W) << 1);
            const vbool4_t mk0 = dw5_mask8(c0, 0, W, vl), mk1 = dw5_mask8(c0, 1, W, vl);
            const vbool4_t mk3 = dw5_mask8(c0, 3, W, vl), mk4 = dw5_mask8(c0, 4, W, vl);
            for (int o0 = 0; o0 < H; o0 += 3) {
                const int rlo = o0 < 2 ? 2 - o0 : 0, rhi = o0 + 4 > H - 1 ? H - 1 - o0 + 2 : 6, nout = H - o0 < 3 ? H - o0 : 3;
                const _Float16 *xr0 = x + ((ptrdiff_t)o0 - 2) * W + c0;
                _Float16 *y0 = y + (size_t)o0 * W + c0;
                switch (mode) {
                case 0: dw5v_group(0, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 1: dw5v_group(1, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                case 2: dw5v_group(2, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                default: dw5v_group(3, xr0, W, wr, b, y0, vl, mk0, mk1, mk3, mk4, rlo, rhi, nout); break;
                }
            }
            c0 += (int)vl;
        }
    }
}

/* variant 3: rolling ring over the whole column chunk. Accumulator A[o mod 5] holds output row o; input row r feeds
 * outputs r-2..r+2 (tap kh = r - o + 2), then output r-2 is complete: store it and re-seed that accumulator with the bias
 * for output r+3. Rows unrolled by 5 so the ring rotation is static. Outputs -2 / -1 (top) take a few wasted FMAs and are
 * never stored; virtual rows H, H+1 only store. Per output: bias, then rows ascending, kw ascending (= (kh, kw) order). */
#define RG_ROW(U) do { const int r_ = r0 + (U); \
    if (r_ < H) { const _Float16 *xr = x + (size_t)r_ * W + c0; \
        if (MODE & 16) { if (r_ + 8 < H) __builtin_prefetch(xr + 8 * W, 0, 3); } \
        _Pragma("GCC unroll 5") for (int kw = 0; kw < 5; kw++) { \
            if (!(MODE & 4) || kw == 0) xv = U_MASKED(kw) ? __riscv_vle16_v_f16m2_m(U_MK(kw), xr + kw - 2, vl) : __riscv_vle16_v_f16m2(xr + kw - 2, vl); \
            RG_ACC(U, -2, kw); RG_ACC(U, -1, kw); RG_ACC(U, 0, kw); RG_ACC(U, 1, kw); RG_ACC(U, 2, kw); } } \
    if (MODE & 8) sink = __riscv_vfadd_vv_f32m4(sink, RG_A(((U) + 3) % 5), vl); \
    { const int o_ = r_ - 2; if (o_ >= 0 && o_ < H && !(MODE & 8)) __riscv_vse16_v_f16m2(y + (size_t)o_ * W + c0, __riscv_vfncvt_f_f_w_f16m2(RG_A(((U) + 3) % 5), vl), vl); \
      RG_A(((U) + 3) % 5) = __riscv_vfmv_v_f_f32m4(b, vl); } } while (0)
#define RG_A(J) (*((J) == 0 ? &A0 : (J) == 1 ? &A1 : (J) == 2 ? &A2 : (J) == 3 ? &A3 : &A4))
#define RG_ACC(U, D, kw) do { const int j_ = ((U) + (D) + 5) % 5; const _Float16 wt_ = wr[(2 - (D)) * 5 + (kw)]; \
    if (U_MASKED(kw)) RG_A(j_) = __riscv_vfwmacc_vf_f32m4_mu(U_MK(kw), RG_A(j_), wt_, xv, vl); \
    else RG_A(j_) = __riscv_vfwmacc_vf_f32m4(RG_A(j_), wt_, xv, vl); } while (0)
static inline __attribute__((always_inline)) NOSCHED void
dw5r_chunk(const int MODE, const _Float16 *x, _Float16 *y, const int H, const int W, const int c0, const _Float16 *wr, const float b, const size_t vl,
           const vbool8_t mk0, const vbool8_t mk1, const vbool8_t mk3, const vbool8_t mk4)
{
    const vfloat32m4_t bv = __riscv_vfmv_v_f_f32m4(b, vl);
    vfloat32m4_t A0 = bv, A1 = bv, A2 = bv, A3 = bv, A4 = bv;
    vfloat16m2_t xv = __riscv_vfmv_v_f_f16m2((_Float16)0, vl);
    vfloat32m4_t sink = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    int r0 = 0;
    for (; r0 + 5 <= H; r0 += 5) { RG_ROW(0); RG_ROW(1); RG_ROW(2); RG_ROW(3); RG_ROW(4); }
    /* tail: real rows r0..H-1 and the two virtual rows H, H+1 (ring position continues) */
    const int left = H + 2 - r0;                       /* 2..6 */
    RG_ROW(0); RG_ROW(1);
    if (left > 2) RG_ROW(2);
    if (left > 3) RG_ROW(3);
    if (left > 4) RG_ROW(4);
    if (left > 5) { r0 += 5; RG_ROW(0); }
    if (MODE & 8) __riscv_vse16_v_f16m2(y + c0, __riscv_vfncvt_f_f_w_f16m2(sink, vl), vl);   /* keep the FMAs live */
}
static inline __attribute__((always_inline)) NOSCHED void dw5_ring_t(const int X, const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W)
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
            switch (mode) {
            case 0: dw5r_chunk(0 | X, x, y, H, W, c0, wr, b, vl, mk0, mk1, mk3, mk4); break;
            case 1: dw5r_chunk(1 | X, x, y, H, W, c0, wr, b, vl, mk0, mk1, mk3, mk4); break;
            case 2: dw5r_chunk(2 | X, x, y, H, W, c0, wr, b, vl, mk0, mk1, mk3, mk4); break;
            default: dw5r_chunk(3 | X, x, y, H, W, c0, wr, b, vl, mk0, mk1, mk3, mk4); break;
            }
            c0 += (int)vl;
        }
    }
}

__attribute__((noinline)) NOSCHED static void dw5_ring(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_ring_t(0, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_ring_pf(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_ring_t(16, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_ring_1ld(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_ring_t(4, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_ring_nost(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_ring_t(8, in, w, bias, out, C, H, W); }
__attribute__((noinline)) NOSCHED static void dw5_ring_fma(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int H, int W) { dw5_ring_t(12, in, w, bias, out, C, H, W); }

typedef struct { int C, H; } shp;
int main(int argc, char **argv)
{
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    shp S[] = {{64, 224}, {128, 112}, {256, 56}, {2, 224}, {8, 112}, {32, 56}, {4, 33}, {2, 61}};
    for (int si = 0; si < 8; si++) {
        const int C = S[si].C, H = S[si].H, K = 5; const size_t P = (size_t)H * H;
        _Float16 *x = aligned_alloc(64, C * P * 2 + 64), *w = aligned_alloc(64, (size_t)C * K * K * 2 + 64), *b = aligned_alloc(64, C * 2 + 64);
        _Float16 *y0 = aligned_alloc(64, C * P * 2 + 64), *y1 = aligned_alloc(64, C * P * 2 + 64);
        uint32_t r = 777;
        for (size_t i = 0; i < C * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)C * K * K; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 2000.0f); }
        for (int i = 0; i < C; i++) b[i] = (_Float16)(i * 0.01f - 0.3f);
        /* special values in the first plane: signed zeros, a subnormal, a large value */
        x[0] = (_Float16)-0.0f; x[1] = (_Float16)0.0f; x[H + 3] = (_Float16)6e-6f; x[2 * H + 7] = (_Float16)60000.0f;
        if (C > 1) b[1] = (_Float16)-0.0f;
        const double mac = (double)C * P * K * K;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_depthwise_conv2d_f16(x, w, b, y0, 1, C, H, H, C, K, K, 1, 1, 2, 2); t = now() - t; if (t < best) best = t; }
        printf("SHAPE C %d HW %d K 5: deployed %.3f ms (%.2f GMAC/s)\n", C, H, best * 1e3, mac / best * 1e-9);
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x55, C * P * 2); double t = now(); dw5_unroll(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   unroll: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x55, C * P * 2); double t = now(); dw5_unroll8(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   unroll8: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x55, C * P * 2); double t = now(); dw5_unroll_pipe(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   pipe: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x55, C * P * 2); double t = now(); dw5_ring(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   ring: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
#define DIAGT(FN, LBL) do { best = 1e9; for (int it = 0; it < iters; it++) { double t = now(); FN(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; } \
        printf("   " LBL ": %.3f ms (%.2f GMAC/s)\n", best * 1e3, mac / best * 1e-9); } while (0)
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x55, C * P * 2); double t = now(); dw5_ring_pf(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   ring+prefetch r+8: %.3f ms (%.2f GMAC/s) %s\n", best * 1e3, mac / best * 1e-9, memcmp(y0, y1, C * P * 2) ? "DIFF" : "SAME");
        DIAGT(dw5_ring_1ld, "ring diag 1 load/row");
        DIAGT(dw5_ring_nost, "ring diag no stores (vfadd sink)");
        DIAGT(dw5_ring_fma, "ring diag 1 load/row + no stores (vfadd sink)");
        best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); dw5_unroll_diag(x, w, b, y1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   diag(1 load/row, wrong by design): %.3f ms (%.2f GMAC/s)\n", best * 1e3, mac / best * 1e-9);
        free(x); free(w); free(b); free(y0); free(y1);
    }
    return 0;
}
