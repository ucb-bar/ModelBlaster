/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: rvv_x60 (SpaceMiT K1) copy of kernels/rvv/rvv_maxpool2d_s8_direct.c with a separable path in front
 *   (k1_kernels round, 2026-12-01); FireSim / K3 builds keep the rvv original.
 *
 *   Why: YOLOv8's SPPF pools (5x5, stride 1, pad 2) run on 5x5 / 10x10 planes at the K1 input sizes, where every
 *   output window is a border window and the rvv kernel takes its scalar per-window path: 0.41 ms per pool for
 *   128 x 5 x 5 at one X60 core (about 5 ns per tap), 1.17 ms for the three pools of yolov8_nano.
 *
 *   Separable path (stride 1, dilation 1, same-size output, any N*C): a max over a KHxKW window equals the max
 *   over KH rows of the max over KW columns. Both passes run over the whole tensor as one flat vector stream
 *   (index i = ((n*C + c)*H + h)*W + w); a tap at column offset d (row offset d*W) is taken in the lanes where
 *   0 <= w + d < W (0 <= h + d < H), from a masked unit-stride load, and the other lanes keep the accumulator.
 *   Padding taps contribute nothing, an all-padding window stays INT8_MIN: the same value as the reference's
 *   max over the in-bounds taps. Every other shape goes to the rvv kernel's code, unchanged below. */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <riscv_vector.h>

static int8_t *mb_x60mp_scratch(size_t n)
{
    static _Thread_local int8_t *buf;
    static _Thread_local size_t cap;
    if (n > cap) {
        int8_t *b = (int8_t *)realloc(buf, n);
        if (!b) return 0;
        buf = b; cap = n;
    }
    return buf;
}

/* One separable pass: dst[i] = max over t in [0, K) of src[i + (t - P) * step] where 0 <= pos(i) + t - P < L,
 * pos(i) = (i / step) % L (step = 1: the column, L = W; step = W: the row, L = H). */
static void mb_x60mp_pass(const int8_t *src, int8_t *dst, size_t total, int step, int L, int K, int P)
{
    size_t vl;
    for (size_t i0 = 0; i0 < total; i0 += vl) {
        vl = __riscv_vsetvl_e8m2(total - i0);
        /* pos lanes in e16 (L < 32768 checked by the caller) */
        vuint32m8_t idx = __riscv_vadd_vx_u32m8(__riscv_vid_v_u32m8(vl), (uint32_t)i0, vl);
        if (step > 1) idx = __riscv_vdivu_vx_u32m8(idx, (uint32_t)step, vl);
        vuint16m4_t pos = __riscv_vncvt_x_x_w_u16m4(__riscv_vremu_vx_u32m8(idx, (uint32_t)L, vl), vl);
        vint8m2_t acc = __riscv_vmv_v_x_i8m2((int8_t)-128, vl);
        for (int t = 0; t < K; t++) {
            const int d = t - P;
            /* lanes with 0 <= pos + d < L: (pos + d) as unsigned < L */
            vbool4_t m = __riscv_vmsltu_vx_u16m4_b4(__riscv_vadd_vx_u16m4(pos, (uint16_t)d, vl), (uint16_t)L, vl);
            vint8m2_t v = __riscv_vle8_v_i8m2_mu(m, acc, src + (ptrdiff_t)i0 + (ptrdiff_t)d * step, vl);
            acc = __riscv_vmax_vv_i8m2(acc, v, vl);
        }
        __riscv_vse8_v_i8m2(dst + i0, acc, vl);
    }
}

static void mb_x60mp_rvv_ref(const int8_t *input, int8_t *output, int N, int C, int IH, int IW,
                             int KH, int KW, int SH, int SW, int PH, int PW, int DH, int DW);

void kernel_maxpool2d_s8(const int8_t *input, int8_t *output,
                         int N, int C, int IH, int IW,
                         int KH, int KW, int SH, int SW,
                         int PH, int PW, int DH, int DW) {
    const int OH = (IH + 2*PH - DH*(KH-1) - 1) / SH + 1;
    const int OW = (IW + 2*PW - DW*(KW-1) - 1) / SW + 1;
    if (SH == 1 && SW == 1 && DH == 1 && DW == 1 && OH == IH && OW == IW && N > 0 && C > 0 &&
        IH > 0 && IW > 0 && IH < 32768 && IW < 32768 && KH <= 32 && KW <= 32 && PH >= 0 && PW >= 0) {
        const size_t total = (size_t)N * C * IH * IW;
        int8_t *tmp = (total < 0xffffffffu) ? mb_x60mp_scratch(total) : 0;
        if (tmp) {
            mb_x60mp_pass(input, tmp, total, 1, IW, KW, PW);     /* columns */
            mb_x60mp_pass(tmp, output, total, IW, IH, KH, PH);   /* rows */
            return;
        }
    }
    mb_x60mp_rvv_ref(input, output, N, C, IH, IW, KH, KW, SH, SW, PH, PW, DH, DW);
}

/* ---- the rvv kernel's code (kernels/rvv/rvv_maxpool2d_s8_direct.c), renamed ---- */
/* Max of the window taps at rows ih0 + kh*DH, cols iw0 + kw*DW that lie inside.
 * Kept scalar: GCC's auto-vectorized form of these short loops (vl of a few bytes)
 * is slower than scalar code on both K3 core types. */
static inline __attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize"))) int8_t mb_x60mp_window(const int8_t *in_nc, int IH, int IW, int ih0, int iw0,
                                int KH, int KW, int DH, int DW)
{
    int kh0 = ih0 < 0 ? (-ih0 + DH - 1) / DH : 0;
    int kh1 = IH - ih0 > 0 ? (IH - ih0 + DH - 1) / DH : 0;
    int kw0 = iw0 < 0 ? (-iw0 + DW - 1) / DW : 0;
    int kw1 = IW - iw0 > 0 ? (IW - iw0 + DW - 1) / DW : 0;
    if (kh1 > KH) kh1 = KH;
    if (kw1 > KW) kw1 = KW;
    int m = -128;
    for (int kh = kh0; kh < kh1; kh++) {
        const int8_t *row = in_nc + (size_t)(ih0 + kh * DH) * IW + iw0;
        for (int kw = kw0; kw < kw1; kw++) {
            int v = row[kw * DW];
            m = v > m ? v : m;
        }
    }
    return (int8_t)m;
}

__attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
static void mb_x60mp_rvv_ref(const int8_t *input, int8_t *output,
                         int N, int C, int IH, int IW,
                         int KH, int KW, int SH, int SW,
                         int PH, int PW, int DH, int DW) {
    int OH = (IH + 2*PH - DH*(KH-1) - 1) / SH + 1;
    int OW = (IW + 2*PW - DW*(KW-1) - 1) / SW + 1;
    if (OH <= 0 || OW <= 0) return;

    /* Interior columns [ow_lo, ow_hi): every kw tap of the window is inside the row. */
    int ow_lo = (PW + SW - 1) / SW;
    /* largest ow*SW with the last tap inside; for SW == 2 the vector path also reads
     * the byte after each tap, so that one must be inside too */
    int last = IW - (SW == 2 ? 2 : 1) + PW - DW * (KW - 1);
    int ow_hi = last >= 0 ? last / SW + 1 : 0;
    if (ow_lo > OW) ow_lo = OW;
    if (ow_hi > OW) ow_hi = OW;
    if (ow_hi < ow_lo) ow_hi = ow_lo;
    /* SW == 2: each tap loads 2*vl contiguous bytes, viewed as 16-bit lanes, and keeps
     * the low (even) byte of each by a narrowing shift, instead of a strided load. */
    int vec = (SW == 1 || SW == 2) && ow_hi - ow_lo >= 16;

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const int8_t *in_nc = input + ((size_t)n*C + c)*IH*IW;
            int8_t *out_nc = output + ((size_t)n*C + c)*OH*OW;

            for (int oh = 0; oh < OH; oh++) {
                int ih0 = oh*SH - PH;
                int8_t *orow = out_nc + (size_t)oh*OW;
                if (!vec) {
                    for (int ow = 0; ow < OW; ow++)
                        orow[ow] = mb_x60mp_window(in_nc, IH, IW, ih0, ow*SW - PW, KH, KW, DH, DW);
                    continue;
                }
                for (int ow = 0; ow < ow_lo; ow++)
                    orow[ow] = mb_x60mp_window(in_nc, IH, IW, ih0, ow*SW - PW, KH, KW, DH, DW);
                size_t vl;
                for (int ow = ow_lo; ow < ow_hi; ow += (int)vl) {
                    vl = __riscv_vsetvl_e8m4((size_t)(ow_hi - ow));   /* 2*vl bytes fit an e8m8 load */
                    vint8m4_t vacc = __riscv_vmv_v_x_i8m4((int8_t)(-128), vl);
                    for (int kh = 0; kh < KH; kh++) {
                        int ih = ih0 + kh*DH;
                        if (ih < 0 || ih >= IH) continue;
                        const int8_t *p = in_nc + (size_t)ih*IW + (size_t)ow*SW - PW;
                        for (int kw = 0; kw < KW; kw++) {
                            vint8m4_t v;
                            if (SW == 1) v = __riscv_vle8_v_i8m4(p + kw*DW, vl);
                            else v = __riscv_vncvt_x_x_w_i8m4(__riscv_vreinterpret_v_i8m8_i16m8(
                                         __riscv_vle8_v_i8m8(p + kw*DW, 2 * vl)), vl);
                            vacc = __riscv_vmax_vv_i8m4(vacc, v, vl);
                        }
                    }
                    __riscv_vse8_v_i8m4(orow + ow, vacc, vl);
                }
                for (int ow = ow_hi; ow < OW; ow++)
                    orow[ow] = mb_x60mp_window(in_nc, IH, IW, ih0, ow*SW - PW, KH, KW, DH, DW);
            }
        }
    }
}
