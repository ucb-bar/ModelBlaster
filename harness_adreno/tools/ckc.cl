// ckc.cl: ALU-pattern microbenchmarks for the fused conv inner loop (ub2 signature). OPS = flops per item per n.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIG __global float *in, __global float *out, __read_only image2d_t big, __read_only image2d_t small, int n, int mask
#define GID ((int)(get_global_id(1) * get_global_size(0) + get_global_id(0)))
#ifndef TP
#define TP 2
#endif
#if TP == 1
#define REP(M) M(0)
#elif TP == 2
#define REP(M) M(0) M(1)
#elif TP == 4
#define REP(M) M(0) M(1) M(2) M(3)
#elif TP == 8
#define REP(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#endif
#ifndef T
#define T half
#endif
#define T8 CAT(T, 8)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
// (1) activation-lane broadcast: acc_j (8 output channels) += a_j.sc * w_c, per iteration 8 c x TP (OPS 128 TP)
#define DA(j) T8 a##j = (T8)(s + (T)(j * 0.01f)), acc##j = (T8)(0);
#define MUL(j) a##j = a##j * kk;
#define M1(c) REP(MC##c)
#define MC0(j) acc##j = mad((T8)(a##j.s0), w0, acc##j);
#define MC1(j) acc##j = mad((T8)(a##j.s1), w1, acc##j);
#define MC2(j) acc##j = mad((T8)(a##j.s2), w2, acc##j);
#define MC3(j) acc##j = mad((T8)(a##j.s3), w3, acc##j);
#define MC4(j) acc##j = mad((T8)(a##j.s4), w4, acc##j);
#define MC5(j) acc##j = mad((T8)(a##j.s5), w5, acc##j);
#define MC6(j) acc##j = mad((T8)(a##j.s6), w6, acc##j);
#define MC7(j) acc##j = mad((T8)(a##j.s7), w7, acc##j);
#define SUMA(j) r += acc##j;
#define WINIT T s = (T)((GID & 1023) * 0.0001f); T8 kk = (T8)(0.999f), w0 = (T8)(s), w1 = w0 + (T)0.1f, w2 = w0 + (T)0.2f, \
    w3 = w0 + (T)0.3f, w4 = w0 + (T)0.4f, w5 = w0 + (T)0.5f, w6 = w0 + (T)0.6f, w7 = w0 + (T)0.7f;
__kernel void m_bc(SIG)
{
    WINIT
    REP(DA)
    for (int i = 0; i < n; i++) {
        REP(MUL)
        M1(0) M1(1) M1(2) M1(3) M1(4) M1(5) M1(6) M1(7)
    }
    T8 r = 0;
    REP(SUMA)
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (2) same, broadcast hoisted per c with scalar temporaries: x = a_j.sc as a scalar variable
#define MS(j, c) { T x = a##j.s##c; acc##j = mad((T8)x, w##c, acc##j); }
// (3) pixel-vector form: 8 accumulators (one per output channel) over 8 pixels; per c: av_c (8 pixels) x scalar w_c.so
//     weight-lane broadcast; per iteration 8 c x 8 o (OPS 1024): pixels 8 = one half8
#define PO(o, c) p##o = mad(av##c, (T8)(w##c.s##o), p##o);
#define PC(c) PO(0, c) PO(1, c) PO(2, c) PO(3, c) PO(4, c) PO(5, c) PO(6, c) PO(7, c)
__kernel void m_px(SIG)
{
    WINIT
    T8 av0 = (T8)(s), av1 = av0 + (T)0.01f, av2 = av0 + (T)0.02f, av3 = av0 + (T)0.03f, av4 = av0 + (T)0.04f, av5 = av0 + (T)0.05f,
       av6 = av0 + (T)0.06f, av7 = av0 + (T)0.07f;
    T8 p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
    for (int i = 0; i < n; i++) {
        av0 *= kk; av1 *= kk; av2 *= kk; av3 *= kk; av4 *= kk; av5 *= kk; av6 *= kk; av7 *= kk;
        PC(0) PC(1) PC(2) PC(3) PC(4) PC(5) PC(6) PC(7)
    }
    T8 r = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7;
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (4) half2-paired pixel form: accumulators per output channel as T2 over 2 pixels, operand (a0.sc, a1.sc) pairs (OPS 256 for 2 px)
#define T2 CAT(T, 2)
#define QO(o, c) q##o = mad(pr##c, (T2)(w##c.s##o), q##o);
#define QC(c) { T2 pr##c = (T2)(a0.s##c, a1.s##c); QO(0, c) QO(1, c) QO(2, c) QO(3, c) QO(4, c) QO(5, c) QO(6, c) QO(7, c) }
__kernel void m_p2(SIG)
{
    WINIT
    T8 a0 = (T8)(s), a1 = a0 + (T)0.01f;
    T2 q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0;
    for (int i = 0; i < n; i++) {
        a0 *= kk; a1 *= kk;
        QC(0) QC(1) QC(2) QC(3) QC(4) QC(5) QC(6) QC(7)
    }
    T2 r = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    out[GID] = (float)(r.s0 + r.s1);
}
// (5) dot form: s_jo (8 input-channel lanes) += a_j (8 ic) * w_o (8 ic), both natural vectors (no lane broadcast);
//     per iteration TP x 8 outputs (OPS 128 TP); the 8 lanes are summed once at the end
#define DO(j, o) s##j##o = mad(a##j, w##o, s##j##o);
#define DJ(j) DO(j, 0) DO(j, 1) DO(j, 2) DO(j, 3) DO(j, 4) DO(j, 5) DO(j, 6) DO(j, 7)
#define DS(j) T8 s##j##0 = 0, s##j##1 = 0, s##j##2 = 0, s##j##3 = 0, s##j##4 = 0, s##j##5 = 0, s##j##6 = 0, s##j##7 = 0;
#define DR(j) r += s##j##0 + s##j##1 + s##j##2 + s##j##3 + s##j##4 + s##j##5 + s##j##6 + s##j##7;
__kernel void m_dt(SIG)
{
    WINIT
    REP(DA)
    REP(DS)
    for (int i = 0; i < n; i++) {
        REP(MUL)
        REP(DJ)
    }
    T8 r = 0;
    REP(DR)
    REP(SUMA)
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (6) accumulate-form ceilings: NC independent half8 accumulators c_i = mad(a_i, b_i, c_i), a_i / b_i loop-invariant
//     (OPS 16 NC); AF = 0 accumulator as addend, AF = 1 as multiplicand (a_f16x8's form: c_i = mad(c_i, b_i, a_i))
#ifndef NC
#define NC 4
#endif
#ifndef AF
#define AF 0
#endif
#if AF
#define XA(i) c##i = mad(c##i, b##i, a##i);
#else
#define XA(i) c##i = mad(a##i, b##i, c##i);
#endif
#define XD(i) T8 a##i = (T8)(s + (T)(i * 0.01f)), b##i = (T8)(0.999f) - (T8)(s * (T)(i * 0.001f)), c##i = (T8)(s);
#if NC == 4
#define XR(M) M(0) M(1) M(2) M(3)
#elif NC == 8
#define XR(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#elif NC == 16
#define XR(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)
#endif
#define XS(i) r += c##i;
__kernel void m_x(SIG)
{
    T s = (T)((GID & 1023) * 0.0001f);
    XR(XD)
    for (int i = 0; i < n; i++) { XR(XA) }
    T8 r = 0;
    XR(XS)
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (7) uniform-operand probe: c_i = mad(a_i, b_i, c_i) with b_i wave-uniform (from n only), a_i per work-item (OPS 16 NC)
#define UD(i) T8 a##i = (T8)(s + (T)(i * 0.01f)), b##i = (T8)((T)(0.999f) - (T)n * (T)(i * 1e-6f)), c##i = (T8)(s);
__kernel void m_u(SIG)
{
    T s = (T)((GID & 1023) * 0.0001f);
    XR(UD)
    for (int i = 0; i < n; i++) { XR(XA) }
    T8 r = 0;
    XR(XS)
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (8) uniform weights changing per iteration from a __constant buffer (uniform index), broadcast-mad as the conv:
//     acc_j += (T8)(a_j.sc) * w_c  with w_c = cw[(i * 8 + c) & 255] (OPS 128 TP)
#define SIGC __constant float *in, __global float *out, __read_only image2d_t big, __read_only image2d_t small, int n, int mask
#define CW(c) T8 w##c = vload8(0, (__constant T *)in + ((i * 8 + c) & 255) * 8);
__kernel void m_cw(SIGC)
{
    T s = (T)((GID & 1023) * 0.0001f);
    T8 kk = (T8)(0.999f);
    REP(DA)
    for (int i = 0; i < n; i++) {
        REP(MUL)
        CW(0) CW(1) CW(2) CW(3) CW(4) CW(5) CW(6) CW(7)
        M1(0) M1(1) M1(2) M1(3) M1(4) M1(5) M1(6) M1(7)
    }
    T8 r = 0;
    REP(SUMA)
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// (9) same with the weights from the small image at a uniform coordinate (texture path, all lanes same texel)
#define IW(c) T8 w##c = as_half8(read_imageui(smallu, smp, (int2)(c, i & 63)));
