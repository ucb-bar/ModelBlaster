/* source: curated */
/* algorithm: rvv_plane */
/* accuracy_class: bit_exact */
/* origin: racing-opt-rvv (2026-11-13). Saturn-only (rvv) per-channel int8 conv,
 * NCHW activations, IHWOC weights ([IC][KH][KW][OC], weight_layout="ihwoc"),
 * output written up x up times (nearest upsample folded in by
 * pipeline/rvv_graph.py; the caller passes pointers already offset to the
 * channel planes of a concat buffer).
 *
 * PIXEL-VECTORISED ("plane") MAC LOOP. The OC-vectorised rvv_pc_i16w puts the
 * output channels in the vector lanes; with OC 12/16 every vwmacc moves only
 * 12-16 lanes and the loop is issue bound (d0 / planner conv.2 at 54-67 % of
 * the 4 MAC/cycle ceiling). Here the lanes are OUTPUT PIXELS:
 *   * the input is copied once into int16 planes with the zero padding built
 *     in ("virtual rows" of pitch Wv; for stride 1 Wv = IW + 2PW, the KW-1
 *     columns per row past OW are computed and dropped). For tap (kh, kw) the
 *     operand of output virtual pixel q is plane[q + kh*Wv + kw]: one
 *     unit-stride vle16 per (tap, pixel chunk), no gather, no bounds checks;
 *   * stride 2: four parity planes per channel ((dy, dx) = row/col parity of
 *     the padded input, i.e. the 2x2 space-to-depth view), built with a
 *     vle16 + vnsrl.wi 0/8 deinterleave; tap (kh, kw) reads parity plane
 *     (kh&1, kw&1) at (kh>>1)*Wv + (kw>>1), Wv = OW + (K-1)/2. This is the
 *     space-to-depth of the first layers (IC 1) and of every stride-2 layer;
 *   * one loaded operand vector feeds a block of up to 6 output channels:
 *     vwmacc.vx (e16 -> e32, int32 accumulators, e32m4 = VLEN/8 pixels) with
 *     the int16 weight as the scalar. 6 accumulators x m4 = 24 registers. The
 *     MAC block is inline asm (one vsetvli per tap under the backend's
 *     --param=vsetvl-strategy=simple);
 *   * per-channel requant on the accumulator vector: vsmul.vx (RNU) with the
 *     channel's multiplier, vnclip.wx (RNU rounding shift + saturate to int16),
 *     clamp at e16, narrow -- the reference's (acc*M + 2^30) >> 31 then
 *     (x + 2^(s-1)) >> s; nonzero output_offset clamps at e32 instead;
 *   * the virtual rows go to a scratch row buffer, then each valid row is
 *     copied to the destination plane (2x upsample: bytes duplicated with an
 *     e16 (x | x << 8) store, row stored twice).
 * Nonzero input/filter offsets, a shift outside [0,31], other strides or
 * oversized layers take the scalar path (same arithmetic). */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
#define __riscv_vsmul_vx_i32m4(a, b, rm, vl) __riscv_vsmul_vx_i32m4(a, b, vl)
#define __riscv_vssra_vx_i32m4(a, b, rm, vl) __riscv_vssra_vx_i32m4(a, b, vl)
#define __riscv_vnclip_wx_i16m2(a, b, rm, vl) __riscv_vnclip_wx_i16m2(a, b, vl)
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif

#ifndef MB_PL_XMAX
#define MB_PL_XMAX (640 * 1024)      /* int16 input-plane elements */
#endif
#ifndef MB_PL_WMAX
#define MB_PL_WMAX (160 * 1024)      /* int16 packed weights */
#endif
#ifndef MB_PL_OMAX
#define MB_PL_OMAX (48 * 1024)       /* virtual output row bytes for one OC block */
#endif
#define MB_PL_OCB 6
static int16_t mb_pl_x[MB_PL_XMAX] __attribute__((aligned(64)));
static int16_t mb_pl_w[MB_PL_WMAX] __attribute__((aligned(64)));
static int8_t mb_pl_o[MB_PL_OMAX] __attribute__((aligned(64)));
static int8_t mb_pl_row[4096] __attribute__((aligned(64)));

static void mb_pl_scalar(const int8_t *input, const int8_t *weight,
        const int32_t *bias, int8_t *output, int N, int IC, int IH, int IW, int OC,
        int KH, int KW, int SH, int SW, int PH, int PW, int ioff, int foff, int ooff,
        const int32_t *mult, const int32_t *shift, int lo, int hi, int up, int wpk)
{
    const int OH = (IH + 2*PH - KH) / SH + 1, OW = (IW + 2*PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
      for (int oc = 0; oc < OC; oc++)
        for (int oh = 0; oh < OH; oh++)
          for (int ow = 0; ow < OW; ow++) {
            int32_t acc = bias ? bias[oc] : 0;
            for (int ic = 0; ic < IC; ic++)
              for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                  const int ih = oh*SH - PH + kh, iw = ow*SW - PW + kw;
                  int32_t v = ioff;
                  if (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
                    v += input[(((size_t)n*IC + ic)*IH + ih)*IW + iw];
                  const size_t wi = wpk ? (((((size_t)(oc / wpk)*IC + ic)*KH + kh)*KW + kw)*wpk + oc % wpk)
                                        : ((((size_t)ic*KH + kh)*KW + kw)*OC + oc);
                  acc += v * ((int32_t)weight[wi] + foff);
                }
            int64_t p = (int64_t)acc * mult[oc];
            p = (p + ((int64_t)1 << 30)) >> 31;
            int32_t s = (int32_t)p; const int sh = shift[oc];
            if (sh > 0) s = (int32_t)(((int64_t)s + ((int64_t)1 << (sh - 1))) >> sh);
            else if (sh < 0) s <<= -sh;
            s += ooff; if (s < lo) s = lo; if (s > hi) s = hi;
            for (int dy = 0; dy < up; dy++)
              for (int dx = 0; dx < up; dx++)
                output[(((size_t)n*OC + oc)*OH*up + oh*up + dy)*(size_t)(OW*up) + ow*up + dx] = (int8_t)s;
          }
}

static void mb_pl_zero16(int16_t *d, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e16m8(n);
        __riscv_vse16_v_i16m8(d, __riscv_vmv_v_x_i16m8(0, vl), vl);
        d += vl; n -= vl;
    }
}
static void mb_pl_zero8(int8_t *d, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vmv_v_x_i8m8(0, vl), vl);
        d += vl; n -= vl;
    }
}
static void mb_pl_copy8(int8_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        __riscv_vse8_v_i8m8(d, __riscv_vle8_v_i8m8(s, vl), vl);
        d += vl; s += vl; n -= vl;
    }
}
/* int8 -> int16 widening copy */
static void mb_pl_widen(int16_t *d, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e8m4(n);
        vint8m4_t b = __riscv_vle8_v_i8m4(s, vl);
        vint16m8_t h = __riscv_vsext_vf2_i16m8(b, vl);
        __riscv_vse16_v_i16m8(d, h, vl);
        d += vl; s += vl; n -= vl;
    }
}
/* deinterleave n byte pairs of an even-aligned row: d0[i] = s[2i], d1[i] = s[2i+1] (widened) */
static void mb_pl_deint(int16_t *d0, int16_t *d1, const int8_t *s, size_t n)
{
    while (n) {
        size_t vl = __riscv_vsetvl_e16m4(n);
        vuint16m4_t p = __riscv_vle16_v_u16m4((const uint16_t *)s, vl);
        vuint8m2_t e = __riscv_vnsrl_wx_u8m2(p, 0, vl);
        vuint8m2_t o = __riscv_vnsrl_wx_u8m2(p, 8, vl);
        __riscv_vse16_v_i16m4(d0, __riscv_vsext_vf2_i16m4(__riscv_vreinterpret_v_u8m2_i8m2(e), vl), vl);
        __riscv_vse16_v_i16m4(d1, __riscv_vsext_vf2_i16m4(__riscv_vreinterpret_v_u8m2_i8m2(o), vl), vl);
        d0 += vl; d1 += vl; s += 2 * vl; n -= vl;
    }
}
/* one output row of n bytes -> 2x upsampled pair of rows (each 2n bytes) */
static void mb_pl_up2_row(int8_t *d, size_t dpitch, const int8_t *s, size_t n)
{
    int8_t *d2 = d + dpitch;
    if (((uintptr_t)d | dpitch) & 1) {
        for (size_t i = 0; i < n; i++) { d[2*i] = d[2*i+1] = d2[2*i] = d2[2*i+1] = s[i]; }
        return;
    }
    while (n) {
        size_t vl = __riscv_vsetvl_e8m2(n);
        vuint8m2_t b = __riscv_vle8_v_u8m2((const uint8_t *)s, vl);
        vuint16m4_t h = __riscv_vzext_vf2_u16m4(b, vl);
        h = __riscv_vor_vv_u16m4(h, __riscv_vsll_vx_u16m4(h, 8, vl), vl);
        __riscv_vse16_v_u16m4((uint16_t *)d, h, vl);
        __riscv_vse16_v_u16m4((uint16_t *)d2, h, vl);
        d += 2 * vl; d2 += 2 * vl; s += vl; n -= vl;
    }
}

/* MAC blocks: one vsetvli, one operand load, NB widening MACs. */
#define MB_PL_MAC6                                                                 \
    { vint16m2_t x_;                                                               \
      __asm__ volatile("vsetvli zero, %7, e16, m2, ta, ma\n\t"                    \
                       "vle16.v %6, (%8)\n\t"                                      \
                       "vwmacc.vx %0, %9, %6\n\t"  "vwmacc.vx %1, %10, %6\n\t"     \
                       "vwmacc.vx %2, %11, %6\n\t" "vwmacc.vx %3, %12, %6\n\t"     \
                       "vwmacc.vx %4, %13, %6\n\t" "vwmacc.vx %5, %14, %6\n\t"     \
                       : "+vr"(a0), "+vr"(a1), "+vr"(a2), "+vr"(a3), "+vr"(a4),    \
                         "+vr"(a5), "=&vr"(x_)                                     \
                       : "r"(vl), "r"(xp), "r"((long)wp[0]), "r"((long)wp[1]),     \
                         "r"((long)wp[2]), "r"((long)wp[3]), "r"((long)wp[4]),     \
                         "r"((long)wp[5]) : "memory"); }
#define MB_PL_MAC4                                                                 \
    { vint16m2_t x_;                                                               \
      __asm__ volatile("vsetvli zero, %5, e16, m2, ta, ma\n\t"                    \
                       "vle16.v %4, (%6)\n\t"                                      \
                       "vwmacc.vx %0, %7, %4\n\t"  "vwmacc.vx %1, %8, %4\n\t"      \
                       "vwmacc.vx %2, %9, %4\n\t"  "vwmacc.vx %3, %10, %4\n\t"     \
                       : "+vr"(a0), "+vr"(a1), "+vr"(a2), "+vr"(a3), "=&vr"(x_)    \
                       : "r"(vl), "r"(xp), "r"((long)wp[0]), "r"((long)wp[1]),     \
                         "r"((long)wp[2]), "r"((long)wp[3]) : "memory"); }
#define MB_PL_MAC2                                                                 \
    { vint16m2_t x_;                                                               \
      __asm__ volatile("vsetvli zero, %3, e16, m2, ta, ma\n\t"                    \
                       "vle16.v %2, (%4)\n\t"                                      \
                       "vwmacc.vx %0, %5, %2\n\t"  "vwmacc.vx %1, %6, %2\n\t"      \
                       : "+vr"(a0), "+vr"(a1), "=&vr"(x_)                          \
                       : "r"(vl), "r"(xp), "r"((long)wp[0]), "r"((long)wp[1])      \
                       : "memory"); }
#define MB_PL_MAC1                                                                 \
    { vint16m2_t x_;                                                               \
      __asm__ volatile("vsetvli zero, %2, e16, m2, ta, ma\n\t"                    \
                       "vle16.v %1, (%3)\n\t"                                      \
                       "vwmacc.vx %0, %4, %1\n\t"                                  \
                       : "+vr"(a0), "=&vr"(x_)                                     \
                       : "r"(vl), "r"(xp), "r"((long)wp[0]) : "memory"); }

/* tap loop: xb = operand base of this chunk; tap offsets in mb_pl_toff (plane
 * index * plane stride + row/col offset); weights NB per tap, contiguous */
#define MB_PL_TAPS(NB, BODY)                                                       \
    { const int16_t *wp = wblk;                                                    \
      for (int t = 0; t < ntap; t++, wp += (NB)) {                                 \
          const int16_t *xp = xb + mb_pl_toff[t];                                  \
          BODY                                                                     \
      } }

static long mb_pl_toff[8192];

/* requant one accumulator vector (vl virtual pixels of channel oc) into dst */
static inline void mb_pl_rq(vint32m4_t a, int8_t *dst, int32_t m, int sh, int off,
                            int lo, int hi, size_t vl)
{
    a = __riscv_vsmul_vx_i32m4(a, m, __RISCV_VXRM_RNU, vl);
    vint16m2_t h;
    if (off == 0) {
        h = __riscv_vnclip_wx_i16m2(a, (size_t)sh, __RISCV_VXRM_RNU, vl);
        h = __riscv_vmax_vx_i16m2(h, (int16_t)lo, vl);
        h = __riscv_vmin_vx_i16m2(h, (int16_t)hi, vl);
    } else {
        if (sh) a = __riscv_vssra_vx_i32m4(a, (size_t)sh, __RISCV_VXRM_RNU, vl);
        a = __riscv_vadd_vx_i32m4(a, off, vl);
        a = __riscv_vmax_vx_i32m4(a, lo, vl);
        a = __riscv_vmin_vx_i32m4(a, hi, vl);
        h = __riscv_vncvt_x_x_w_i16m2(a, vl);
    }
    __riscv_vse8_v_i8m1(dst, __riscv_vncvt_x_x_w_i8m1(h, vl), vl);
}

void kernel_conv2d_s8_pc_n(const int8_t *input, const int8_t *weight,
                           const int32_t *bias, int8_t *output,
                           int N, int IC, int IH, int IW, int OC,
                           int KH, int KW, int SH, int SW, int PH, int PW,
                           int input_offset, int filter_offset, int output_offset,
                           const int32_t *output_multiplier,
                           const int32_t *output_shift,
                           int activation_min, int activation_max, int up, int wpk)
{
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");   /* RNU */
    const int OH = (IH + 2*PH - KH) / SH + 1, OW = (IW + 2*PW - KW) / SW + 1;
    const size_t VL = __riscv_vsetvlmax_e32m4();
    int ok = input_offset == 0 && filter_offset == 0 && (up == 1 || up == 2)
             && ((SH == 1 && SW == 1) || (SH == 2 && SW == 2 && KH == KW));
    for (int oc = 0; ok && oc < OC; oc++)
        if (output_shift[oc] < 0 || output_shift[oc] > 31) ok = 0;
    /* geometry */
    const int s2 = (SH == 2);
    const int Wv = s2 ? OW + (KW - 1) / 2 : IW + 2 * PW;
    const int Hv = s2 ? OH + (KH - 1) / 2 : IH + 2 * PH;       /* rows per plane */
    const size_t Q = (size_t)OH * Wv;                          /* virtual output pixels */
    const size_t Qp = (Q + VL - 1) / VL * VL;
    const size_t over = s2 ? (size_t)((KH - 1) / 2) * Wv + (KW - 1) / 2 : (size_t)(KH - 1) * Wv + (KW - 1);
    size_t PS = Qp + over;                                     /* plane stride (elements) */
    if (PS < (size_t)Hv * Wv) PS = (size_t)Hv * Wv;
    PS = (PS + 31) & ~(size_t)31;
    const int nplanes = IC * (s2 ? 4 : 1);
    const int ntap = IC * KH * KW;
    const int nOCB = (OC + MB_PL_OCB - 1) / MB_PL_OCB;
    if (wpk && wpk != MB_PL_OCB) ok = 0;
    if ((size_t)nplanes * PS > MB_PL_XMAX || (size_t)nOCB * MB_PL_OCB * ntap > MB_PL_WMAX
        || (size_t)MB_PL_OCB * Qp > MB_PL_OMAX || ntap > 8192 || 2 * (size_t)Wv + 2 > sizeof(mb_pl_row)
        || (size_t)IW + 2 * PW > sizeof(mb_pl_row) || N != 1)
        ok = 0;
    if (!ok) {
        mb_pl_scalar(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                     input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                     activation_min, activation_max, up, wpk);
        return;
    }
    /* 1. int16 planes with the zero padding built in */
    mb_pl_zero16(mb_pl_x, (size_t)nplanes * PS);
    if (!s2) {
        for (int c = 0; c < IC; c++)
            for (int h = 0; h < IH; h++)
                mb_pl_widen(mb_pl_x + (size_t)c * PS + (size_t)(h + PH) * Wv + PW,
                            input + ((size_t)c * IH + h) * IW, (size_t)IW);
    } else {
        /* parity plane (dy, dx), row r, col j = Xpad[2r+dy][2j+dx] */
        const int rowb = 2 * Wv;      /* padded row bytes staged (cols 0 .. 2Wv-1) */
        for (int c = 0; c < IC; c++)
            for (int r = 0; r < Hv; r++)
                for (int dy = 0; dy < 2; dy++) {
                    const int ih = 2 * r + dy - PH;
                    if (ih < 0 || ih >= IH) continue;          /* stays zero */
                    /* stage the padded row: cols j -> X[ih][j - PW] */
                    int n0 = IW; if (n0 > rowb - PW) n0 = rowb - PW;
                    mb_pl_zero8(mb_pl_row, (size_t)rowb);
                    if (n0 > 0) mb_pl_copy8(mb_pl_row + PW, input + ((size_t)c * IH + ih) * IW, (size_t)n0);
                    int16_t *p0 = mb_pl_x + (size_t)(c * 4 + dy * 2 + 0) * PS + (size_t)r * Wv;
                    int16_t *p1 = mb_pl_x + (size_t)(c * 4 + dy * 2 + 1) * PS + (size_t)r * Wv;
                    mb_pl_deint(p0, p1, mb_pl_row, (size_t)Wv);
                }
    }
    /* 2. tap offsets (same order as the packed weights: ic, kh, kw) */
    for (int ic = 0, t = 0; ic < IC; ic++)
        for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++, t++)
                mb_pl_toff[t] = s2 ? (long)(ic * 4 + (kh & 1) * 2 + (kw & 1)) * (long)PS
                                       + (long)(kh >> 1) * Wv + (kw >> 1)
                                   : (long)ic * (long)PS + (long)kh * Wv + kw;
    /* 3. weights as int16, per OC block [tap][MB_PL_OCB] (tail block zero-padded): packed
     * at compile time (wpk, pipeline/rvv_graph.py) -> one widening copy; else repacked */
    if (wpk) {
        mb_pl_widen(mb_pl_w, weight, (size_t)nOCB * MB_PL_OCB * ntap);
    } else {
        for (int b = 0; b < nOCB; b++) {
            const int oc0 = b * MB_PL_OCB;
            int16_t *wb = mb_pl_w + (size_t)b * MB_PL_OCB * ntap;
            for (int t = 0; t < ntap; t++)
                for (int j = 0; j < MB_PL_OCB; j++)
                    wb[(size_t)t * MB_PL_OCB + j] = oc0 + j < OC ? weight[(size_t)t * OC + oc0 + j] : 0;
        }
    }
    /* 4. MAC + requant per OC block and pixel chunk, then copy rows out */
    const size_t oplane = (size_t)OH * up * OW * up;
    for (int b = 0; b < nOCB; b++) {
        const int oc0 = b * MB_PL_OCB, nb = OC - oc0 < MB_PL_OCB ? OC - oc0 : MB_PL_OCB;
        const int16_t *wblk = mb_pl_w + (size_t)b * MB_PL_OCB * ntap;
        for (size_t q0 = 0; q0 < Q; q0 += VL) {
            const size_t vl = Q - q0 < VL ? Q - q0 : VL;
            const int16_t *xb = mb_pl_x + q0;
            int8_t *ob = mb_pl_o + q0;
#define MB_PL_INIT(A, J) vint32m4_t A = __riscv_vmv_v_x_i32m4(bias ? bias[oc0 + (J)] : 0, vl)
#define MB_PL_RQ(A, J) mb_pl_rq(A, ob + (size_t)(J) * Qp, output_multiplier[oc0 + (J)], \
                                output_shift[oc0 + (J)], output_offset, activation_min, activation_max, vl)
            if (nb == 6) {
                MB_PL_INIT(a0, 0); MB_PL_INIT(a1, 1); MB_PL_INIT(a2, 2);
                MB_PL_INIT(a3, 3); MB_PL_INIT(a4, 4); MB_PL_INIT(a5, 5);
                MB_PL_TAPS(6, MB_PL_MAC6)
                MB_PL_RQ(a0, 0); MB_PL_RQ(a1, 1); MB_PL_RQ(a2, 2);
                MB_PL_RQ(a3, 3); MB_PL_RQ(a4, 4); MB_PL_RQ(a5, 5);
            } else if (nb >= 4) {
                /* 4 (+ 1 for nb 5) */
                {
                    MB_PL_INIT(a0, 0); MB_PL_INIT(a1, 1); MB_PL_INIT(a2, 2); MB_PL_INIT(a3, 3);
                    const int16_t *wb0 = wblk;
                    { const int16_t *wp = wb0;
                      for (int t = 0; t < ntap; t++, wp += MB_PL_OCB) { const int16_t *xp = xb + mb_pl_toff[t]; MB_PL_MAC4 } }
                    MB_PL_RQ(a0, 0); MB_PL_RQ(a1, 1); MB_PL_RQ(a2, 2); MB_PL_RQ(a3, 3);
                }
                if (nb == 5) {
                    MB_PL_INIT(a0, 4);
                    { const int16_t *wp = wblk + 4;
                      for (int t = 0; t < ntap; t++, wp += MB_PL_OCB) { const int16_t *xp = xb + mb_pl_toff[t]; MB_PL_MAC1 } }
                    MB_PL_RQ(a0, 4);
                }
            } else {
                int j = 0;
                for (; j + 2 <= nb; j += 2) {
                    MB_PL_INIT(a0, j); MB_PL_INIT(a1, j + 1);
                    { const int16_t *wp = wblk + j;
                      for (int t = 0; t < ntap; t++, wp += MB_PL_OCB) { const int16_t *xp = xb + mb_pl_toff[t]; MB_PL_MAC2 } }
                    MB_PL_RQ(a0, j); MB_PL_RQ(a1, j + 1);
                }
                if (j < nb) {
                    MB_PL_INIT(a0, j);
                    { const int16_t *wp = wblk + j;
                      for (int t = 0; t < ntap; t++, wp += MB_PL_OCB) { const int16_t *xp = xb + mb_pl_toff[t]; MB_PL_MAC1 } }
                    MB_PL_RQ(a0, j);
                }
            }
#undef MB_PL_INIT
#undef MB_PL_RQ
        }
        /* rows out */
        for (int j = 0; j < nb; j++) {
            const int8_t *src = mb_pl_o + (size_t)j * Qp;
            int8_t *dst = output + (size_t)(oc0 + j) * oplane;
            if (up == 1) {
                if (Wv == OW) mb_pl_copy8(dst, src, (size_t)OH * OW);
                else for (int oh = 0; oh < OH; oh++)
                    mb_pl_copy8(dst + (size_t)oh * OW, src + (size_t)oh * Wv, (size_t)OW);
            } else {
                for (int oh = 0; oh < OH; oh++)
                    mb_pl_up2_row(dst + (size_t)oh * 2 * (2 * OW), (size_t)2 * OW,
                                  src + (size_t)oh * Wv, (size_t)OW);
            }
        }
    }
}
#undef MB_PL_MAC6
#undef MB_PL_MAC4
#undef MB_PL_MAC2
#undef MB_PL_MAC1
#undef MB_PL_TAPS
