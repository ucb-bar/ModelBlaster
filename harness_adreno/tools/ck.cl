// ck.cl: Adreno ceiling microbenchmarks for tools/ub2.c (signature: in, out, big, small, n, mask).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SIG __global float *in, __global float *out, __read_only image2d_t big, __read_only image2d_t small, int n, int mask
#define GID ((int)(get_global_id(1) * get_global_size(0) + get_global_id(0)))
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

// ---------------------------------------------------------------- ALU rates (OPS = flops per item per n)
// f32: 8 independent float4 chains = 32 FMA / iteration (OPS 64)
__kernel void a_f32x4(SIG)
{
    float s = GID * 1e-7f;
    float4 a0 = s, a1 = s + 1, a2 = s + 2, a3 = s + 3, a4 = s + 4, a5 = s + 5, a6 = s + 6, a7 = s + 7;
    float4 b = 0.999f + s * 1e-9f, c = 1e-4f;
    for (int i = 0; i < n; i++) {
        a0 = mad(a0, b, c); a1 = mad(a1, b, c); a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a4 = mad(a4, b, c); a5 = mad(a5, b, c); a6 = mad(a6, b, c); a7 = mad(a7, b, c);
    }
    float4 r = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[GID] = r.x + r.y + r.z + r.w;
}
// f32 scalar, 16 chains (OPS 32)
__kernel void a_f32s(SIG)
{
    float s = GID * 1e-7f, b = 0.999f + s * 1e-9f, c = 1e-4f;
    float a0 = s, a1 = s + 1, a2 = s + 2, a3 = s + 3, a4 = s + 4, a5 = s + 5, a6 = s + 6, a7 = s + 7;
    float a8 = s + 8, a9 = s + 9, aa = s + 10, ab = s + 11, ac = s + 12, ad = s + 13, ae = s + 14, af = s + 15;
    for (int i = 0; i < n; i++) {
        a0 = mad(a0, b, c); a1 = mad(a1, b, c); a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a4 = mad(a4, b, c); a5 = mad(a5, b, c); a6 = mad(a6, b, c); a7 = mad(a7, b, c);
        a8 = mad(a8, b, c); a9 = mad(a9, b, c); aa = mad(aa, b, c); ab = mad(ab, b, c);
        ac = mad(ac, b, c); ad = mad(ad, b, c); ae = mad(ae, b, c); af = mad(af, b, c);
    }
    out[GID] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + aa + ab + ac + ad + ae + af;
}
// f32 one dependent chain (OPS 2): with one wave this is the FMA latency
__kernel void a_f32dep(SIG)
{
    float a = GID * 1e-7f, b = 0.999f + a * 1e-9f, c = 1e-4f;
    for (int i = 0; i < n; i++) a = mad(a, b, c);
    out[GID] = a;
}
// f16 with VW-wide vectors, 32 / VW... chains: all variants do 32 half FMA / iteration (OPS 64)
#define HCH(T, init) T a0 = init, a1 = a0 + (T)0.01h, a2 = a0 + (T)0.02h, a3 = a0 + (T)0.03h, a4 = a0 + (T)0.04h, \
    a5 = a0 + (T)0.05h, a6 = a0 + (T)0.06h, a7 = a0 + (T)0.07h; T b = (T)(0.999h), c = (T)(0.0001h) + init * (T)0.001h;
__kernel void a_f16x4(SIG)
{
    half s = (half)(GID & 1023) * 0.0001h;
    HCH(half4, (half4)s)
    for (int i = 0; i < n; i++) {
        a0 = mad(a0, b, c); a1 = mad(a1, b, c); a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a4 = mad(a4, b, c); a5 = mad(a5, b, c); a6 = mad(a6, b, c); a7 = mad(a7, b, c);
    }
    half4 r = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[GID] = (float)(r.x + r.y + r.z + r.w);
}
__kernel void a_f16x2(SIG)          // 16 half2 chains
{
    half s = (half)(GID & 1023) * 0.0001h;
    HCH(half2, (half2)s)
    half2 d0 = a0 + (half2)0.1h, d1 = a1 + (half2)0.1h, d2 = a2 + (half2)0.1h, d3 = a3 + (half2)0.1h;
    half2 d4 = a4 + (half2)0.1h, d5 = a5 + (half2)0.1h, d6 = a6 + (half2)0.1h, d7 = a7 + (half2)0.1h;
    for (int i = 0; i < n; i++) {
        a0 = mad(a0, b, c); a1 = mad(a1, b, c); a2 = mad(a2, b, c); a3 = mad(a3, b, c);
        a4 = mad(a4, b, c); a5 = mad(a5, b, c); a6 = mad(a6, b, c); a7 = mad(a7, b, c);
        d0 = mad(d0, b, c); d1 = mad(d1, b, c); d2 = mad(d2, b, c); d3 = mad(d3, b, c);
        d4 = mad(d4, b, c); d5 = mad(d5, b, c); d6 = mad(d6, b, c); d7 = mad(d7, b, c);
    }
    half2 r = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
    out[GID] = (float)(r.x + r.y);
}
__kernel void a_f16x8(SIG)          // 4 half8 chains
{
    half s = (half)(GID & 1023) * 0.0001h;
    half8 a0 = (half8)s, a1 = a0 + (half8)0.01h, a2 = a0 + (half8)0.02h, a3 = a0 + (half8)0.03h;
    half8 b = (half8)0.999h, c = (half8)0.0001h + a0 * (half8)0.001h;
    for (int i = 0; i < n; i++) { a0 = mad(a0, b, c); a1 = mad(a1, b, c); a2 = mad(a2, b, c); a3 = mad(a3, b, c); }
    half8 r = a0 + a1 + a2 + a3;
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
__kernel void a_f16s(SIG)           // 32 scalar half chains (OPS 64)
{
    half s = (half)(GID & 1023) * 0.0001h, b = 0.999h, c = 0.0001h + s;
    half8 v0 = (half8)s, v1 = v0 + 0.1h, v2 = v0 + 0.2h, v3 = v0 + 0.3h;
    half a0 = v0.s0, a1 = v0.s1 + 0.01h, a2 = v0.s2 + 0.02h, a3 = v0.s3 + 0.03h, a4 = v0.s4 + 0.04h, a5 = v0.s5 + 0.05h,
         a6 = v0.s6 + 0.06h, a7 = v0.s7 + 0.07h;
    half e0 = v1.s0, e1 = v1.s1 + 0.01h, e2 = v1.s2 + 0.02h, e3 = v1.s3 + 0.03h, e4 = v1.s4 + 0.04h, e5 = v1.s5 + 0.05h,
         e6 = v1.s6 + 0.06h, e7 = v1.s7 + 0.07h;
    half f0 = v2.s0, f1 = v2.s1 + 0.01h, f2 = v2.s2 + 0.02h, f3 = v2.s3 + 0.03h, f4 = v2.s4 + 0.04h, f5 = v2.s5 + 0.05h,
         f6 = v2.s6 + 0.06h, f7 = v2.s7 + 0.07h;
    half g0 = v3.s0, g1 = v3.s1 + 0.01h, g2 = v3.s2 + 0.02h, g3 = v3.s3 + 0.03h, g4 = v3.s4 + 0.04h, g5 = v3.s5 + 0.05h,
         g6 = v3.s6 + 0.06h, g7 = v3.s7 + 0.07h;
#define M8(p) p##0 = mad(p##0, b, c); p##1 = mad(p##1, b, c); p##2 = mad(p##2, b, c); p##3 = mad(p##3, b, c); \
    p##4 = mad(p##4, b, c); p##5 = mad(p##5, b, c); p##6 = mad(p##6, b, c); p##7 = mad(p##7, b, c);
    for (int i = 0; i < n; i++) { M8(a) M8(e) M8(f) M8(g) }
    out[GID] = (float)(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + f0 + f1 + f2 + f3 + f4 +
                       f5 + f6 + f7 + g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7);
}
__kernel void a_f16dep(SIG)         // one dependent half chain (OPS 2)
{
    half a = (half)(GID & 1023) * 0.0001h, b = 0.999h, c = 0.0001h;
    for (int i = 0; i < n; i++) a = mad(a, b, c);
    out[GID] = (float)a;
}
// half -> float conversion cost: per iteration 8 converts + 32 fp32 FMA + one half8 multiply (OPS = 64 flops)
// vs a_cvtref: the same with a float8 multiply and no converts
__kernel void a_cvt(SIG)
{
    float s = GID * 1e-7f;
    half8 h = (half8)((half)(GID & 1023) * 0.0001h), hk = (half8)0.999h;
    float8 c0 = s, c1 = s + 1, c2 = s + 2, c3 = s + 3, b0 = 0.5f, b1 = 0.25f, b2 = 0.125f, b3 = 0.0625f;
    for (int i = 0; i < n; i++) {
        h = h * hk;
        float8 f = convert_float8(h);
        c0 = mad(f, b0, c0); c1 = mad(f, b1, c1); c2 = mad(f, b2, c2); c3 = mad(f, b3, c3);
    }
    float8 r = c0 + c1 + c2 + c3;
    out[GID] = r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7;
}
__kernel void a_cvtref(SIG)
{
    float s = GID * 1e-7f;
    float8 h = (float8)((GID & 1023) * 0.0001f), hk = (float8)0.999f;
    float8 c0 = s, c1 = s + 1, c2 = s + 2, c3 = s + 3, b0 = 0.5f, b1 = 0.25f, b2 = 0.125f, b3 = 0.0625f;
    for (int i = 0; i < n; i++) {
        h = h * hk;
        c0 = mad(h, b0, c0); c1 = mad(h, b1, c1); c2 = mad(h, b2, c2); c3 = mad(h, b3, c3);
    }
    float8 r = c0 + c1 + c2 + c3;
    out[GID] = r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7;
}
// mixed products: c(float) += (float)ha * (float)hb with both operands half and changing (mad32 candidate)
__kernel void a_mix(SIG)
{
    float s = GID * 1e-7f;
    half8 h = (half8)((half)(GID & 1023) * 0.0001h), hk = (half8)0.999h, g0 = 0.5h, g1 = 0.25h, g2 = 0.125h, g3 = 0.0625h;
    float8 c0 = s, c1 = s + 1, c2 = s + 2, c3 = s + 3;
    for (int i = 0; i < n; i++) {
        h = h * hk;
        c0 = mad(convert_float8(h), convert_float8(g0), c0); c1 = mad(convert_float8(h), convert_float8(g1), c1);
        c2 = mad(convert_float8(h), convert_float8(g2), c2); c3 = mad(convert_float8(h), convert_float8(g3), c3);
        g0 = g0 * hk;
    }
    float8 r = c0 + c1 + c2 + c3;
    out[GID] = r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7;
}

// ---------------------------------------------------------------- load paths (OPS = bytes per item per n)
// buffer float4 loads, 4 independent per iteration (OPS 64); address = (gid * 4 + i * 4096 + j * 1024) & mask (float4s)
__kernel void l_buf4(SIG)
{
    __global float4 *p = (__global float4 *)in;
    int g = GID;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int b = g + i * 4096;
        s0 += p[b & mask]; s1 += p[(b + 1024) & mask]; s2 += p[(b + 2048) & mask]; s3 += p[(b + 3072) & mask];
    }
    float4 r = s0 + s1 + s2 + s3;
    out[g] = r.x + r.y + r.z + r.w;
}
// buffer half8 loads (16 B, 4 per iteration, OPS 64), consumed as half adds (no converts)
__kernel void l_bufh8(SIG)
{
    __global half *p = (__global half *)in;
    int g = GID;
    half8 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int b = g + i * 4096;
        s0 += vload8(b & mask, p); s1 += vload8((b + 1024) & mask, p); s2 += vload8((b + 2048) & mask, p);
        s3 += vload8((b + 3072) & mask, p);
    }
    half8 r = s0 + s1 + s2 + s3;
    out[g] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}
// buffer half4 loads (8 B, 4 per iteration, OPS 32)
__kernel void l_bufh4(SIG)
{
    __global half *p = (__global half *)in;
    int g = GID;
    half4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int b = g + i * 4096;
        s0 += vload4(b & mask, p); s1 += vload4((b + 1024) & mask, p); s2 += vload4((b + 2048) & mask, p);
        s3 += vload4((b + 3072) & mask, p);
    }
    half4 r = s0 + s1 + s2 + s3;
    out[g] = (float)(r.s0 + r.s1 + r.s2 + r.s3);
}
// broadcast buffer loads: every fibre of a work-group row reads the same address (the A-operand pattern), OPS 64
__kernel void l_bcast(SIG)
{
    __global float4 *p = (__global float4 *)in;
    int g = (int)get_global_id(1);
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int b = g * 64 + i * 4;
        s0 += p[b & mask]; s1 += p[(b + 1) & mask]; s2 += p[(b + 2) & mask]; s3 += p[(b + 3) & mask];
    }
    float4 r = s0 + s1 + s2 + s3;
    out[GID] = r.x + r.y + r.z + r.w;
}
// image RGBA-float reads (16 B / texel, 4 per iteration, OPS 64): x = gid0 (& mask), y = i (+ gid1) & 2047, big image
__kernel void l_img(SIG)
{
    int x = (int)get_global_id(0) & mask & 2047, y0 = (int)get_global_id(1);
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int y = (y0 + i * 4) & 2047;
        s0 += read_imagef(big, smp, (int2)(x, y)); s1 += read_imagef(big, smp, (int2)(x, y + 1));
        s2 += read_imagef(big, smp, (int2)(x, y + 2)); s3 += read_imagef(big, smp, (int2)(x, y + 3));
    }
    float4 r = s0 + s1 + s2 + s3;
    out[GID] = r.x + r.y + r.z + r.w;
}
// image reads from the 64 x 64 image (texture-cache resident), OPS 64
__kernel void l_imgs(SIG)
{
    int x = (int)get_global_id(0) & 63, y0 = (int)get_global_id(1);
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int y = (y0 + i * 4) & 63;
        s0 += read_imagef(small, smp, (int2)(x, y)); s1 += read_imagef(small, smp, (int2)(x, y + 1));
        s2 += read_imagef(small, smp, (int2)(x, y + 2)); s3 += read_imagef(small, smp, (int2)(x, y + 3));
    }
    float4 r = s0 + s1 + s2 + s3;
    out[GID] = r.x + r.y + r.z + r.w;
}
// image reads consumed as half8 (the gemm8 B path incl. as_half8, adds in half; OPS 64)
__kernel void l_imgh8(SIG)
{
    int x = (int)get_global_id(0) & mask & 2047, y0 = (int)get_global_id(1);
    half8 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int y = (y0 + i * 4) & 2047;
        s0 += as_half8(read_imagef(big, smp, (int2)(x, y))); s1 += as_half8(read_imagef(big, smp, (int2)(x, y + 1)));
        s2 += as_half8(read_imagef(big, smp, (int2)(x, y + 2))); s3 += as_half8(read_imagef(big, smp, (int2)(x, y + 3)));
    }
    half8 r = s0 + s1 + s2 + s3;
    out[GID] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}

// ---------------------------------------------------------------- loads + FMAs: R fp32 FMA (float8 lanes) per 16-byte texel
// one texel per iteration (as_half8 + convert), then FR float8 mads on it (OPS = flops = 16 * FR)
#ifndef FR
#define FR 4
#endif
#ifndef XM
#define XM 63
#endif
#ifndef YM
#define YM 31
#endif
#ifndef BSRC
#define BSRC 0
#endif
// BSRC 0: texel (x & XM, y & YM) of the big image; 1: buffer vload8 (coalesced, same footprint); 2: buffer vload8
// shared by all fibres with the same gid1 %% 8 (the gemm8 A pattern); 3: no load
#ifdef SGS
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ATTR_SG __attribute__((qcom_reqd_sub_group_size(SGS)))
#else
#define ATTR_SG
#endif
__kernel ATTR_SG void m_tex(SIG)
{
    int x = (int)get_global_id(0) & XM, y0 = (int)get_global_id(1);
    float s = GID * 1e-7f;
    float8 c0 = s, c1 = s + 1, c2 = s + 2, c3 = s + 3, c4 = s + 4, c5 = s + 5, c6 = s + 6, c7 = s + 7;
    for (int i = 0; i < n; i++) {
#if BSRC == 0
        float8 f = convert_float8(as_half8(read_imagef(big, smp, (int2)(x, (y0 + i) & YM))));
#elif BSRC == 1
        float8 f = convert_float8(vload8(((y0 + i) & YM) * (XM + 1) + x, (__global half *)in));
#elif BSRC == 2
        float8 f = convert_float8(vload8(((y0 + i) & YM) * 8 + (int)get_global_id(1) % 8, (__global half *)in));
#else
        float8 f = (float8)(i * 1e-6f);
#endif
        c0 = mad(f, (float8)(s), c0);
#if FR > 1
        c1 = mad(f, (float8)(s + 1), c1);
#endif
#if FR > 2
        c2 = mad(f, (float8)(s + 2), c2);
#endif
#if FR > 3
        c3 = mad(f, (float8)(s + 3), c3);
#endif
#if FR > 4
        c4 = mad(f, (float8)(s + 4), c4);
#endif
#if FR > 5
        c5 = mad(f, (float8)(s + 5), c5);
#endif
#if FR > 6
        c6 = mad(f, (float8)(s + 6), c6);
#endif
#if FR > 7
        c7 = mad(f, (float8)(s + 7), c7);
#endif
    }
    float8 r = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    out[GID] = r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7;
}

// image reads where every fibre of the work-group reads the same texel (broadcast through the texture path), OPS 64
__kernel void l_imgb(SIG)
{
    int y0 = (int)get_group_id(0) & 31;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int y = (y0 + i * 4) & 63;
        s0 += read_imagef(small, smp, (int2)(i & 63, y)); s1 += read_imagef(small, smp, (int2)(i & 63, y + 1));
        s2 += read_imagef(small, smp, (int2)(i & 63, y + 2)); s3 += read_imagef(small, smp, (int2)(i & 63, y + 3));
    }
    float4 r = s0 + s1 + s2 + s3;
    out[GID] = r.x + r.y + r.z + r.w;
}
// sub-group shuffles: 4 independent float4 shuffles per iteration (OPS = 16 shuffled floats), SH 0: sub_group_broadcast
// (lane i & 7), 1: sub_group_shuffle (lane ^ 1 index), 2: qcom_sub_group_shuffle_xor (width wave)
#ifndef SH
#define SH 0
#endif
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#if SH == 0
#define SHF(v, i) sub_group_broadcast(v, (uint)((i) & 7))
#elif SH == 1
#define SHF(v, i) sub_group_shuffle(v, get_sub_group_local_id() ^ 1u)
#else
#define SHF(v, i) qcom_sub_group_shuffle_xor(v, 1u, CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
#endif
__kernel void l_shf(SIG)
{
    float s = GID * 1e-7f;
    float a0 = s, a1 = s + 1, a2 = s + 2, a3 = s + 3, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (int i = 0; i < n; i++) {
        b0 += SHF(a0, i); b1 += SHF(a1, i); b2 += SHF(a2, i); b3 += SHF(a3, i);
        a0 += 1e-3f; a1 += 1e-3f; a2 += 1e-3f; a3 += 1e-3f;
    }
    out[GID] = b0 + b1 + b2 + b3;
}

// occupancy probe: one dependent fp32 chain per fibre (latency-bound) + PAD live float4 registers that the loop keeps
// alive; throughput is proportional to the number of resident waves (OPS 2)
#ifndef PAD
#define PAD 0
#endif
__kernel ATTR_SG void a_occ(SIG)
{
    float a = GID * 1e-7f, b = 0.999f + a * 1e-9f, c = 1e-4f;
    float4 p[PAD + 1];
    for (int j = 0; j <= PAD; j++) p[j] = (float4)(in[(GID + j * 64) & 0xfffff]);
    for (int i = 0; i < n; i++) {
        a = mad(a, b, c);
        if (a == 12345.0f) {                     /* never true: keeps p[] live in registers across the loop */
#pragma unroll
            for (int j = 0; j <= PAD; j++) p[j] = p[j] * a;
        }
    }
    float4 r = 0;
#pragma unroll
    for (int j = 0; j <= PAD; j++) r += p[j];
    out[GID] = a + r.x + r.y + r.z + r.w;
}
// buffer loads of 8 halves as one float4 (as_half8 reinterpretation; the gemm8 A operand), 4 per iteration, OPS 64
__kernel void l_bufh8f(SIG)
{
    __global float4 *p = (__global float4 *)in;
    int g = GID;
    half8 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i++) {
        int b = g + i * 4096;
        s0 += as_half8(p[b & mask]); s1 += as_half8(p[(b + 1024) & mask]); s2 += as_half8(p[(b + 2048) & mask]);
        s3 += as_half8(p[(b + 3072) & mask]);
    }
    half8 r = s0 + s1 + s2 + s3;
    out[g] = (float)(r.s0 + r.s1 + r.s2 + r.s3 + r.s4 + r.s5 + r.s6 + r.s7);
}

// half stores: 8 floats -> 8 binary16 per work-item and iteration, convert_half8 + vstore8 (ST 0) vs vstore_half8
// (ST 1, round-to-nearest-even incl. subnormals) vs vstore_half8_rte (ST 2); OPS = output bytes (16 per n)
#ifndef STM
#define STM 0
#endif
__kernel void l_st(SIG)
{
    int g = GID;
    __global half *o = (__global half *)out;
    float8 v = vload8(g & 0xffff, in) * 1e-3f;
    for (int i = 0; i < n; i++) {
        long idx = ((long)i * get_global_size(0) * get_global_size(1) + g) & 0x3fffff;
#if STM == 0
        vstore8(convert_half8(v), idx, o);
#elif STM == 1
        vstore_half8(v, idx, o);
#else
        vstore_half8_rte(v, idx, o);
#endif
        v *= 0.999f;
    }
}
