/* dw3t.h (idle-opt, session 5): template for 3x3 stride-1 pad-1 "same" depthwise variants (bench only).
 * Define before including: NAME, L (m4/m8: fp32 acc LMUL), H (m2/m4: fp16 LMUL), BN (mask ratio 8/4), G (rows per group, 0 = ring),
 * SL (0: 3 loads per row, 1: one load + vfslide1up / vfslide1down), IL (1: FMAs interleaved across accumulators, kw outer). Per output: acc = bias, taps in (kh, kw) order, out-of-range
 * taps skipped (masked FMA at the column edges, row skipped at the plane edges): bit-exact to the reference. */
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define VF32 CAT(CAT(vfloat32, L), _t)
#define VF16 CAT(CAT(vfloat16, H), _t)
#define VB CAT(CAT(vbool, BN), _t)
#define FMV CAT(__riscv_vfmv_v_f_f32, L)
#define FMA CAT(__riscv_vfwmacc_vf_f32, L)
#define FMAM CAT(CAT(__riscv_vfwmacc_vf_f32, L), _mu)
#define LD CAT(__riscv_vle16_v_f16, H)
#define LDM CAT(CAT(__riscv_vle16_v_f16, H), _m)
#define ST CAT(__riscv_vse16_v_f16, H)
#define NCV CAT(__riscv_vfncvt_f_f_w_f16, H)
#define SLUP CAT(__riscv_vfslide1up_vf_f16, H)
#define SLDN CAT(__riscv_vfslide1down_vf_f16, H)
#define VSETVL CAT(__riscv_vsetvl_e32, L)
#define VID CAT(__riscv_vid_v_u32, L)
#define MSNE CAT(CAT(CAT(__riscv_vmsne_vx_u32, L), _b), BN)

#ifndef DW3_SINK
#define DW3_SINK
static volatile uint16_t dw3_sink;
#endif
#ifndef DW3_L1B
#define DW3_L1B 32768
#endif
#ifndef DW3T_ATTR
#if defined(__GNUC__) && !defined(__clang__)
#define DW3T_ATTR __attribute__((optimize("O3", "no-schedule-insns")))
#else
#define DW3T_ATTR
#endif
#endif
/* masked(kw): kw 0 at the left edge chunk (MODE bit 0), kw 2 at the right edge chunk (MODE bit 1) */
#define DW3_MASKED(kw) (((MODE & 1) && (kw) == 0) || ((MODE & 2) && (kw) == 2))
#define DW3_MK(kw) ((kw) == 0 ? mL : mR)
/* the three shifted views of input row xr: X0 = x[c0-1+j], X1 = x[c0+j], X2 = x[c0+1+j] */
#if SL
#define DW3_ROW(xr) const VF16 X1 = LD((xr), vl); \
    const VF16 X0 = SLUP(X1, (MODE & 1) ? (_Float16)0.0f : (xr)[-1], vl); \
    const VF16 X2 = SLDN(X1, (MODE & 2) ? (_Float16)0.0f : (xr)[vl], vl);
#else
#define DW3_ROW(xr) const VF16 X0 = (MODE & 1) ? LDM(mL, (xr) - 1, vl) : LD((xr) - 1, vl); \
    const VF16 X1 = LD((xr), vl); \
    const VF16 X2 = (MODE & 2) ? LDM(mR, (xr) + 1, vl) : LD((xr) + 1, vl);
#endif
/* PF bit 0: prefetch.r of the same (row, chunk) line of the next channel's input plane; bit 1: prefetch.w of its output */
#define DW3_PF(xr, yr) if ((PF & 3) && pfo) { if (PF & 1) __builtin_prefetch((xr) + pfo, 0, 3); if (PF & 2) __builtin_prefetch((yr) + pfo, 1, 3); }
/* PF bit 2 / bit 3: prefetch.r / prefetch.w of the current plane PFD rows ahead (ring only) */
#ifndef PFD
#define PFD 4
#endif
#define DW3_PFC(xr, yr, r) if ((PF & 12) && (r) + PFD < Hh) { if (PF & 4) __builtin_prefetch((xr) + PFD * W, 0, 3); if (PF & 8) __builtin_prefetch((yr) + PFD * W, 1, 3); }
#if IL == 2
#define DW3_ROWS(xr)
#else
#define DW3_ROWS(xr) DW3_ROW(xr)
#endif
#define DW3_F(AI, kh, kw, XV) do { if (DW3_MASKED(kw)) AI = FMAM(DW3_MK(kw), AI, wr[(kh) * 3 + (kw)], XV, vl); \
                                 else AI = FMA(AI, wr[(kh) * 3 + (kw)], XV, vl); } while (0)

#if G > 0
/* grouped: G output rows o0..o0+G-1 from the G+2 input rows o0-1..o0+G (R = 0..G+1); output I uses R = I..I+2 with kh = R - I */
static inline __attribute__((always_inline)) DW3T_ATTR void
CAT(NAME, _grp)(const int MODE, const _Float16 *xr0, const int W, const _Float16 *wr, const float b, _Float16 *y0, const size_t vl,
                const VB mL, const VB mR, const int rlo, const int rhi, const int nout, const ptrdiff_t pfo)
{
    VF32 a0 = FMV(b, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
#pragma GCC unroll 10
    for (int R = 0; R < G + 2; R++) {
        if (R < rlo || R > rhi) continue;
        const _Float16 *xr = xr0 + (ptrdiff_t)R * W;
        DW3_PF(xr, y0 + (ptrdiff_t)(R - 1) * W)
        DW3_ROW(xr)
#if IL
#define DW3_A(I, AI, kw, XV) do { const int kh_ = R - (I); if ((I) < G && kh_ >= 0 && kh_ <= 2) DW3_F(AI, kh_, kw, XV); } while (0)
#define DW3_K(kw, XV) DW3_A(0, a0, kw, XV); DW3_A(1, a1, kw, XV); DW3_A(2, a2, kw, XV); DW3_A(3, a3, kw, XV); \
            DW3_A(4, a4, kw, XV); DW3_A(5, a5, kw, XV); DW3_A(6, a6, kw, XV); DW3_A(7, a7, kw, XV);
        DW3_K(0, X0) DW3_K(1, X1) DW3_K(2, X2)
#undef DW3_K
#else
#define DW3_A(I, AI) do { const int kh_ = R - (I); if ((I) < G && kh_ >= 0 && kh_ <= 2) { \
            DW3_F(AI, kh_, 0, X0); DW3_F(AI, kh_, 1, X1); DW3_F(AI, kh_, 2, X2); } } while (0)
        DW3_A(0, a0); DW3_A(1, a1); DW3_A(2, a2); DW3_A(3, a3); DW3_A(4, a4); DW3_A(5, a5); DW3_A(6, a6); DW3_A(7, a7);
#endif
#undef DW3_A
    }
    ST(y0, NCV(a0, vl), vl);
    if (G > 1 && nout > 1) ST(y0 + (ptrdiff_t)W, NCV(a1, vl), vl);
    if (G > 2 && nout > 2) ST(y0 + (ptrdiff_t)2 * W, NCV(a2, vl), vl);
    if (G > 3 && nout > 3) ST(y0 + (ptrdiff_t)3 * W, NCV(a3, vl), vl);
    if (G > 4 && nout > 4) ST(y0 + (ptrdiff_t)4 * W, NCV(a4, vl), vl);
    if (G > 5 && nout > 5) ST(y0 + (ptrdiff_t)5 * W, NCV(a5, vl), vl);
    if (G > 6 && nout > 6) ST(y0 + (ptrdiff_t)6 * W, NCV(a6, vl), vl);
    if (G > 7 && nout > 7) ST(y0 + (ptrdiff_t)7 * W, NCV(a7, vl), vl);
}
__attribute__((noinline)) DW3T_ATTR static void NAME(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out,
                                                    int C, int Hh, int W)
{
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * Hh * W, *wc = w + (size_t)c * 9;
        _Float16 *y = out + (size_t)c * Hh * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 wr[9];
#pragma GCC unroll 9
        for (int k = 0; k < 9; k++) wr[k] = wc[k];
        const ptrdiff_t pfo = c + 1 < C ? (ptrdiff_t)Hh * W : 0;
        if (PF & 64) { size_t tn = (size_t)Hh * W; vuint16m8_t sk = __riscv_vmv_v_x_u16m8(0, __riscv_vsetvlmax_e16m8());
            for (size_t o = 0; o < tn;) { size_t tv = __riscv_vsetvl_e16m8(tn - o);
                sk = __riscv_vor_vv_u16m8_tu(sk, sk, __riscv_vle16_v_u16m8((const uint16_t *)x + o, tv), tv); o += tv; }
            dw3_sink = __riscv_vmv_x_s_u16m8_u16(sk); }
        if ((PF & 32) && pfo) for (size_t o = 0; o < (size_t)Hh * W; o += 32) __builtin_prefetch(y + pfo + o, 1, 3);
        for (int c0 = 0; c0 < W;) {
            const size_t vl = VSETVL(W - c0);
            const int mode = (c0 == 0) | ((c0 + (int)vl == W) << 1);
            const VB mL = MSNE(VID(vl), 0, vl), mR = MSNE(VID(vl), (uint32_t)vl - 1, vl);
            for (int o0 = 0; o0 < Hh; o0 += G) {
                const int rlo = o0 == 0 ? 1 : 0, rhi = Hh - o0 < G + 1 ? Hh - o0 : G + 1, nout = Hh - o0 < G ? Hh - o0 : G;
                const _Float16 *xr0 = x + ((ptrdiff_t)o0 - 1) * W + c0;
                _Float16 *y0 = y + (size_t)o0 * W + c0;
                switch (mode) {
                case 0: CAT(NAME, _grp)(0, xr0, W, wr, b, y0, vl, mL, mR, rlo, rhi, nout, pfo); break;
                case 1: CAT(NAME, _grp)(1, xr0, W, wr, b, y0, vl, mL, mR, rlo, rhi, nout, pfo); break;
                case 2: CAT(NAME, _grp)(2, xr0, W, wr, b, y0, vl, mL, mR, rlo, rhi, nout, pfo); break;
                default: CAT(NAME, _grp)(3, xr0, W, wr, b, y0, vl, mL, mR, rlo, rhi, nout, pfo); break;
                }
            }
            c0 += (int)vl;
        }
    }
}
#else
/* ring: per column chunk, input row r feeds output r+1 (kh 0), r (kh 1), r-1 (kh 2); output r-1 is stored after row r.
 * Three accumulators rotate (unrolled by 3). Output order per pixel: kh ascending = rows ascending. */
static inline __attribute__((always_inline)) DW3T_ATTR void
CAT(NAME, _col)(const int MODE, const _Float16 *x, const int Hh, const int W, const _Float16 *wr, const float b, _Float16 *y,
                const size_t vl, const VB mL, const VB mR, const int top, const int bot, const ptrdiff_t pfo)
{
    /* before row r: P = output r-1, Q = output r, N = output r+1 (fresh). Band of Hh output rows: top / bot = the halo row
     * above / below exists (kh 0 of output 0 first, kh 2 of output Hh-1 last). */
    VF32 P = FMV(b, vl), Q = P, N = P;
    if (top) { const _Float16 *xr = x - W; DW3_ROW(xr) DW3_F(Q, 0, 0, X0); DW3_F(Q, 0, 1, X1); DW3_F(Q, 0, 2, X2); }
#define DW3_BOT(V) do { if (bot) { const _Float16 *xr = x + (ptrdiff_t)Hh * W; DW3_ROW(xr) \
        DW3_F(V, 2, 0, X0); DW3_F(V, 2, 1, X1); DW3_F(V, 2, 2, X2); } } while (0)
#define DW3_STEP(P, Q, N, r) do { const _Float16 *xr = x + (ptrdiff_t)(r) * W; DW3_PF(xr, y + (ptrdiff_t)(r) * W) DW3_PFC(xr, y + (ptrdiff_t)(r) * W, r) DW3_ROWS(xr) \
        DW3_RF(P, Q, N, r) \
        if ((r) >= 1) { ST(y + (ptrdiff_t)((r) - 1) * W, NCV(P, vl), vl); P = FMV(b, vl); } } while (0)
#if IL == 2
#define DW3_LK(kw) ((kw) == 0 ? ((MODE & 1) ? LDM(mL, xr - 1, vl) : LD(xr - 1, vl)) : (kw) == 1 ? LD(xr, vl) : ((MODE & 2) ? LDM(mR, xr + 1, vl) : LD(xr + 1, vl)))
#define DW3_RK(P, Q, N, r, kw) do { const VF16 XK = DW3_LK(kw); if ((r) >= 1) DW3_F(P, 2, kw, XK); DW3_F(Q, 1, kw, XK); if ((r) + 1 < Hh) DW3_F(N, 0, kw, XK); } while (0);
#define DW3_RF(P, Q, N, r) DW3_RK(P, Q, N, r, 0) DW3_RK(P, Q, N, r, 1) DW3_RK(P, Q, N, r, 2)
#elif IL
#define DW3_RK(P, Q, N, r, kw, XV) if ((r) >= 1) DW3_F(P, 2, kw, XV); DW3_F(Q, 1, kw, XV); if ((r) + 1 < Hh) DW3_F(N, 0, kw, XV);
#define DW3_RF(P, Q, N, r) DW3_RK(P, Q, N, r, 0, X0) DW3_RK(P, Q, N, r, 1, X1) DW3_RK(P, Q, N, r, 2, X2)
#else
#define DW3_RF(P, Q, N, r) if ((r) >= 1) { DW3_F(P, 2, 0, X0); DW3_F(P, 2, 1, X1); DW3_F(P, 2, 2, X2); } \
        DW3_F(Q, 1, 0, X0); DW3_F(Q, 1, 1, X1); DW3_F(Q, 1, 2, X2); \
        if ((r) + 1 < Hh) { DW3_F(N, 0, 0, X0); DW3_F(N, 0, 1, X1); DW3_F(N, 0, 2, X2); }
#endif
    int r = 0;
    for (; r + 3 <= Hh; r += 3) {
        DW3_STEP(P, Q, N, r);      /* after: Q = out r, N = out r+1, P = fresh (out r+2) */
        DW3_STEP(Q, N, P, r + 1);
        DW3_STEP(N, P, Q, r + 2);
    }
    if (r < Hh) { DW3_STEP(P, Q, N, r); r++;
        if (r < Hh) { DW3_STEP(Q, N, P, r); r++; DW3_BOT(N); ST(y + (ptrdiff_t)(r - 1) * W, NCV(N, vl), vl); }
        else { DW3_BOT(Q); ST(y + (ptrdiff_t)(r - 1) * W, NCV(Q, vl), vl); }
    } else { DW3_BOT(P); ST(y + (ptrdiff_t)(r - 1) * W, NCV(P, vl), vl); }
#undef DW3_STEP
#undef DW3_BOT
#undef DW3_RF
#undef DW3_RK
}
__attribute__((noinline)) DW3T_ATTR static void NAME(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out,
                                                    int C, int Hh, int W)
{
    for (int c = 0; c < C; c++) {
        const _Float16 *x = in + (size_t)c * Hh * W, *wc = w + (size_t)c * 9;
        _Float16 *y = out + (size_t)c * Hh * W;
        const float b = bias ? (float)bias[c] : 0.0f;
        _Float16 wr[9];
#pragma GCC unroll 9
        for (int k = 0; k < 9; k++) wr[k] = wc[k];
        const ptrdiff_t pfo = c + 1 < C ? (ptrdiff_t)Hh * W : 0;
        /* PF bit 4 / 5: at channel start, prefetch.r the whole next input plane / prefetch.w the whole next output plane */
        if ((PF & 48) && pfo) for (size_t o = 0; o < (size_t)Hh * W; o += 32) {
            if (PF & 16) __builtin_prefetch(x + pfo + o, 0, 3);
            if (PF & 32) __builtin_prefetch(y + pfo + o, 1, 3); }
        const int band = (BAND > 0 && (size_t)Hh * W * 2 > DW3_L1B) ? BAND : Hh;
        for (int o_lo = 0; o_lo < Hh; o_lo += band) {
          const int hb = Hh - o_lo < band ? Hh - o_lo : band, top = o_lo > 0, bot = o_lo + hb < Hh;
          const _Float16 *xb = x + (size_t)o_lo * W; _Float16 *yb = y + (size_t)o_lo * W;
          /* PF bit 6: stage the band's input rows (halos included) into L1 by one sequential vector read */
          if (PF & 64) { const _Float16 *t0 = xb - (top ? W : 0); size_t tn = (size_t)(hb + top + bot) * W;
              vuint16m8_t sk = __riscv_vmv_v_x_u16m8(0, __riscv_vsetvlmax_e16m8());
              for (size_t o = 0; o < tn;) { size_t tv = __riscv_vsetvl_e16m8(tn - o);
                  sk = __riscv_vor_vv_u16m8_tu(sk, sk, __riscv_vle16_v_u16m8((const uint16_t *)t0 + o, tv), tv); o += tv; }
              dw3_sink = __riscv_vmv_x_s_u16m8_u16(sk); }
          for (int c0 = 0; c0 < W;) {
            const size_t vl = VSETVL(W - c0);
            const int mode = (c0 == 0) | ((c0 + (int)vl == W) << 1);
            const VB mL = MSNE(VID(vl), 0, vl), mR = MSNE(VID(vl), (uint32_t)vl - 1, vl);
            switch (mode) {
            case 0: CAT(NAME, _col)(0, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot, pfo); break;
            case 1: CAT(NAME, _col)(1, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot, pfo); break;
            case 2: CAT(NAME, _col)(2, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot, pfo); break;
            default: CAT(NAME, _col)(3, xb + c0, hb, W, wr, b, yb + c0, vl, mL, mR, top, bot, pfo); break;
            }
            c0 += (int)vl;
          }
        }
    }
}
#endif
#undef NAME
#undef L
#undef H
#undef BN
#undef G
#undef SL
#undef IL
#undef BAND
#undef PF
#undef PFD
#undef DW3_ROW
#undef DW3_ROWS
#undef DW3_LK
