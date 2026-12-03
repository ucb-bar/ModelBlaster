/* dlm16.cl: the DiffuseLoco student (Kris's dlm.onnx, one eps step) as ONE persistent OpenCL launch on the Adreno 623.
 *
 * Launch: exactly NWG = 2 work-groups of 256 fibres (one per half of the SP: a single work-group only reaches half the
 * SP's issue rate, measured 53 vs 107 GFLOP/s), synchronised by a device-scope spin barrier (0.42 us).
 * Numerics: fp16 weights (image), fp16 GEMM inputs (local memory), fp32 products and accumulation (one RNE rounding per
 * fp16 store), fp32 residual stream, LayerNorm, softmax, GELU, Mish (Softplus = log1p(exp(x)), no threshold), biases.
 * GEMMs split by columns between the two work-groups; LayerNorm, attention and the input embeddings run in both
 * work-groups redundantly (no exchange needed). linear2 / enc2 are split-K across the two work-groups (partials in
 * global scratch). Weight layout: see scripts/export_dlm16.py. Offsets (P_*, PL_*) come from the weight file as -D. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define NWG 2
#ifndef SPIN_MAX
#define SPIN_MAX 16384           /* legitimate waits measured <= 285 spins; a timeout = the work-groups are not co-resident */
#endif
#ifndef INL
#define INL inline __attribute__((always_inline))
#endif
#define LS 256
#define D 256
#define T 16                    /* action tokens */
#define TM 17                   /* memory tokens */
#define MR 20                   /* memory rows padded to the 4-row tile */
#define BH 128                  /* image band height (k pairs) */
#ifndef HM
#define HM 0                    /* 8: fp16 partial dot products of 8 terms, fp32 accumulation across blocks (opt-in) */
#endif

/* global scratch (floats) */
#define S_X     0                               /* residual [2][16][256] fp32 (ping-pong per layer) */
#define S_PART  (S_X + 2 * T * D)                   /* split-K partials [2][MR][256] fp32 */
#define S_QKV   (S_PART + 2 * MR * D)           /* [16][768] half (stored in float slots / 2) */
#define S_CQ    (S_QKV + T * 768 / 2)           /* [16][256] half */
#define S_MKV   (S_CQ + T * D / 2)              /* [6][17][512] half: per layer [k | v] */
#define S_EPS   (S_MKV + 6 * TM * 512 / 2)
#define S_XACT  (S_EPS + T * 12)                /* action: current x [16][12] */
#define S_ACT   (S_XACT + T * 12)               /* fp32 pre-activations [2][MR][512] (enc1 / linear1, per work-group) */
#define S_TOTAL (S_ACT + 2 * MR * 512)

__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define TX(x, y) as_half8(read_imageui(W, smp, (int2)(x, y)))

/* ---- device-wide barrier between the NWG work-groups (monotonic counter; host passes the base) ---- */
static INL void gbar(volatile __global atomic_int *cnt, int *gen)
{
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    *gen += NWG;
    if (get_local_id(0) == 0) {
        atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel, memory_scope_device);
        int spins = 0;          /* bounded: if the other work-group is not resident the launch fails instead of hanging */
        if (!atomic_load_explicit(cnt + 1, memory_order_relaxed, memory_scope_device))       /* after a timeout: no more waits */
            while (atomic_load_explicit(cnt, memory_order_acquire, memory_scope_device) < *gen)
                if (++spins > SPIN_MAX) { atomic_fetch_add_explicit(cnt + 1, 1, memory_order_relaxed, memory_scope_device); break; }
        atomic_fetch_max_explicit(cnt + 2, spins, memory_order_relaxed, memory_scope_device);
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
}
#define LBAR() barrier(CLK_LOCAL_MEM_FENCE)

/* ---- the 4 x 4 GEMM tile: rows a[0..3][kk], columns n4*4..+4 of the matrix at (x0, y0) with N4 = N/4 texel columns per
 * k quarter, k pairs kp0 .. kp0 + 4 * nkb. a points at row 0 of the tile, lda in halves, A local half. ---- */
#if HM == 8
#define ROWT(x, C) { half4 p = (half4)(x.s0) * w0.lo; p = mad((half4)(x.s1), w0.hi, p); p = mad((half4)(x.s2), w1.lo, p); \
    p = mad((half4)(x.s3), w1.hi, p); p = mad((half4)(x.s4), w2.lo, p); p = mad((half4)(x.s5), w2.hi, p); \
    p = mad((half4)(x.s6), w3.lo, p); p = mad((half4)(x.s7), w3.hi, p); C += convert_float4(p); }
#define WCV(h) (h)
#define ACV(h) (h)
#else
#define MAD4(s, w, acc) acc = mad((float4)(s), w, acc)
#define ROWT(x, C) { MAD4(x.s0, w0.lo, C); MAD4(x.s1, w0.hi, C); MAD4(x.s2, w1.lo, C); MAD4(x.s3, w1.hi, C); \
    MAD4(x.s4, w2.lo, C); MAD4(x.s5, w2.hi, C); MAD4(x.s6, w3.lo, C); MAD4(x.s7, w3.hi, C); }
#define WCV(h) convert_float8(h)
#define ACV(h) convert_float8(h)
#endif
static INL void tile44(__local const half *a, int lda, __read_only image2d_t W, int x0, int y0, int N4, int n4, int kp0,
                          int nkb, float4 *o0, float4 *o1, float4 *o2, float4 *o3)
{
    float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#ifdef SKIP_GEMM
    nkb = nkb > 0 ? 1 : 0;
#endif
    for (int kb = 0; kb < nkb; kb++) {
        int kp = kp0 + kb * 4, x = x0 + n4 + (kp >> 7) * N4, y = y0 + (kp & 127);
        half8 h0 = TX(x, y), h1 = TX(x, y + 1), h2 = TX(x, y + 2), h3 = TX(x, y + 3);
        half8 g0 = vload8(kb, a), g1 = vload8(kb, a + lda), g2 = vload8(kb, a + 2 * lda), g3 = vload8(kb, a + 3 * lda);
#if HM == 8
        half8 w0 = h0, w1 = h1, w2 = h2, w3 = h3, x0_ = g0, x1_ = g1, x2_ = g2, x3_ = g3;
#else
        float8 w0 = WCV(h0), w1 = WCV(h1), w2 = WCV(h2), w3 = WCV(h3);
        float8 x0_ = ACV(g0), x1_ = ACV(g1), x2_ = ACV(g2), x3_ = ACV(g3);
#endif
        ROWT(x0_, c0) ROWT(x1_, c1) ROWT(x2_, c2) ROWT(x3_, c3)
    }
    *o0 = c0; *o1 = c1; *o2 = c2; *o3 = c3;
}

/* ---- elementwise ---- */
#ifdef SKIP_ACT
#define gelu(x) (x)
#define mish(x) (x)
#define gelu4(x) (x)
#define mish4(x) (x)
#else
static INL float4 gelu4(float4 x) { return x * (erf(x / 1.4142135381698608f) + 1.0f) * 0.5f; }
static INL float4 mish4(float4 x) { return x * tanh(log1p(exp(x))); }
static INL float gelu(float x) { return x * (erf(x / 1.4142135381698608f) + 1.0f) * 0.5f; }
static INL float mish(float x) { return x * tanh(log1p(exp(x))); }   /* ONNX Softplus = ln(exp(x) + 1), no threshold */
#endif
#define V4F(v, f) (float4)(f(v.x), f(v.y), f(v.z), f(v.w))

/* ---- activation pass: n4 float4 of fp32 pre-activations (this work-group's scratch) -> local half, one float4 per fibre
 * at a time (kept out of the GEMM epilogue: the transcendental code there raised the register allocation until the two
 * work-groups were no longer co-resident). ---- */
#define ACT_PASS(F, act, dst, n4)                                                                                     \
    {                                                                                                                 \
        barrier(CLK_GLOBAL_MEM_FENCE);                                                                                \
        for (int i = get_local_id(0); i < (n4); i += LS) vstore4(convert_half4(F(vload4(i, act))), i, dst);           \
        LBAR();                                                                                                       \
    }

/* ---- LayerNorm of 16 rows of 256 (fp32) into local half dst [16][256]. Input x (+ p0 + p1 + pb when p0 != 0: the
 * pending linear2 partials of the previous layer); when xw != 0 the input row values are written to xw for this
 * work-group's column half (the residual stream; xw != x). Both work-groups compute all rows. Fibre f: row f / 16, columns
 * 16 * (f % 16) .. +16. Two-pass mean / variance (as ONNX). ---- */
static INL void layernorm(__global const float *x, __global const float *p0, __global const float *p1, __global const float *pb,
                      __global float *xw, __global const float *g, __global const float *b, __local half *dst, __local float *red)
{
    int lid = get_local_id(0), r = lid >> 4, c4 = (lid & 15) * 4;          /* c4: float4 column index */
#ifdef SKIP_LN
    dst[lid] = (half)x[lid]; LBAR(); return;
#endif
    __global const float4 *xr = (__global const float4 *)(x + r * D) + c4;
    float4 v0 = xr[0], v1 = xr[1], v2 = xr[2], v3 = xr[3];
    if (p0) {
        __global const float4 *a = (__global const float4 *)(p0 + r * D) + c4, *bq = (__global const float4 *)(p1 + r * D) + c4;
        __global const float4 *bb = (__global const float4 *)pb + c4;
        v0 += a[0] + bq[0] + bb[0]; v1 += a[1] + bq[1] + bb[1]; v2 += a[2] + bq[2] + bb[2]; v3 += a[3] + bq[3] + bb[3];
    }
    float4 s4 = (v0 + v1) + (v2 + v3);
    red[lid] = (s4.x + s4.y) + (s4.z + s4.w);
    LBAR();
    float mean = 0;
    for (int i = 0; i < 16; i++) mean += red[(r << 4) + i];
    mean *= (1.0f / D);
    float4 d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float4 q4 = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    LBAR();
    red[lid] = (q4.x + q4.y) + (q4.z + q4.w);
    LBAR();
    float var = 0;
    for (int i = 0; i < 16; i++) var += red[(r << 4) + i];
    float rs = 1.0f / sqrt(var * (1.0f / D) + 9.999999747378752e-06f);
    __global const float4 *g4 = (__global const float4 *)g + c4, *b4 = (__global const float4 *)b + c4;
    __local half *o = dst + r * D + c4 * 4;
    vstore4(convert_half4(d0 * rs * g4[0] + b4[0]), 0, o); vstore4(convert_half4(d1 * rs * g4[1] + b4[1]), 0, o + 4);
    vstore4(convert_half4(d2 * rs * g4[2] + b4[2]), 0, o + 8); vstore4(convert_half4(d3 * rs * g4[3] + b4[3]), 0, o + 12);
    if (xw && (c4 >> 5) == (int)get_group_id(0)) {
        __global float4 *xo = (__global float4 *)(xw + r * D) + c4;
        xo[0] = v0; xo[1] = v1; xo[2] = v2; xo[3] = v3;
    }
    LBAR();
}

/* ---- attention for all 8 heads (both work-groups), output into local half dst [16][256].
 * q: global half [16][qs] at column h*32; k, v: global half rows of stride ks, columns h*32; nk keys.
 * Fibre f: head f / 32, query (f / 2) % 16, output dims 16 * (f % 2) .. +16. fp32 scores; online softmax (running max,
 * rescaled sums; no private arrays). ---- */
#ifdef SKIP_ATT
#define attention(q, qs, k, v, ks, nk, mask, dst, stage) { dst[get_local_id(0)] = q[get_local_id(0)]; }
#else
static INL void attention(__global const half *q, int qs, __global const half *k, __global const half *v, int ks, int nk,
                          __global const float *mask, __local half *dst, __local half *stage)
{
    int lid = get_local_id(0), h = lid >> 5, qi = (lid >> 1) & 15, dh = lid & 1;
    __local half *LK = stage, *LV = stage + TM * D;            /* all heads' k, v: [nk][256] each (<= 17 KB) */
    for (int i = lid; i < nk * 32; i += LS) {
        int j = i >> 5, p = i & 31;
        vstore8(vload8(0, k + j * ks + p * 8), 0, LK + j * D + p * 8);
        vstore8(vload8(0, v + j * ks + p * 8), 0, LV + j * D + p * 8);
    }
    __global const half *qr = q + qi * qs + h * 32;
    float8 q0 = convert_float8(vload8(0, qr)), q1 = convert_float8(vload8(1, qr));
    float8 q2 = convert_float8(vload8(2, qr)), q3 = convert_float8(vload8(3, qr));
    LBAR();
    float m = -INFINITY, z = 0;
    float8 o0 = 0, o1 = 0;
    for (int j = 0; j < nk; j++) {
        __local const half *kr = LK + j * D + h * 32, *vr = LV + j * D + h * 32 + dh * 16;
        float8 a = q0 * convert_float8(vload8(0, kr)) + q1 * convert_float8(vload8(1, kr));
        a += q2 * convert_float8(vload8(2, kr)) + q3 * convert_float8(vload8(3, kr));
        float4 a4 = a.lo + a.hi;
        float sj = ((a4.x + a4.y) + (a4.z + a4.w)) * 0.17677669529663687f + mask[qi * nk + j];
        float mn = fmax(m, sj);
        if (mn == -INFINITY) continue;                  /* every score so far masked */
        float sc = exp(m - mn), p = exp(sj - mn);
        z = z * sc + p;
        o0 = mad((float8)p, convert_float8(vload8(0, vr)), o0 * sc);
        o1 = mad((float8)p, convert_float8(vload8(1, vr)), o1 * sc);
        m = mn;
    }
    float iz = 1.0f / z;
    vstore8(convert_half8(o0 * iz), 0, dst + qi * D + h * 32 + dh * 16);
    vstore8(convert_half8(o1 * iz), 0, dst + qi * D + h * 32 + dh * 16 + 8);
}
#endif

/* ---- one eps step: xin [16][12], temb [256], cond [8][45] (fp32) -> eps [16][12] in S + S_EPS (fp32; written by work-group 0,
 * fibres 0..191: the caller's glue runs in those fibres right after). ---- */
static INL void step_body(__read_only image2d_t W, __global const float *P, __global float *S, __global const float *xin,
                      __global const float *temb, __global const float *cond, volatile __global atomic_int *bar, int *gen_,
                      __local half *LBIG, __local half *LSM, __local float *red, int stop, int skipmem,
                      __global const half *MTrow)
{
    int ph = 0;                                    /* phase profiler: return after phase `stop` (0 = run all) */
#define PH() if (++ph == stop) { *gen_ = gen; return; }
    __local float4 *LP = (__local float4 *)LBIG;   /* split-K partials (aliases LBIG) */
    const int w = get_group_id(0), lid = get_local_id(0);
    int gen = *gen_;
    __global half *QKV = (__global half *)(S + S_QKV), *CQ = (__global half *)(S + S_CQ), *MKV = (__global half *)(S + S_MKV);
    __global float *X = S + S_X, *PART = S + S_PART;       /* X: the layer's residual (ping-pong X0 / X1) */
    __global float *ACT = S + S_ACT + get_group_id(0) * MR * 512;

    /* P0: memory input [temb; cond_obs_emb(8); cond_obs_emb_2(8)] + cond_pos -> LSM (half, rows 17..19 zero);
     *     X = input_emb(x) + pos (this work-group's column half) */
    for (int e = lid; e < (skipmem ? 0 : MR * D); e += LS) {
        int r = e / D, c = e % D;
        float v = 0;
        if (r == 0) v = temb[c];
        else if (r <= 8) {
            __global const float *cr = cond + (r - 1) * 45, *wt = P + P_COND1WT + c;
            float a = P[P_COND1B + c];
            for (int k = 0; k < 6; k++) a = mad(cr[k], wt[k * D], a);
            for (int k = 0; k < 36; k++) a = mad(cr[9 + k], wt[(6 + k) * D], a);
            v = a;
        } else if (r < TM) {
            __global const float *cr = cond + (r - 9) * 45 + 6, *wt = P + P_COND2WT + c;
            v = mad(cr[2], wt[2 * D], mad(cr[1], wt[D], mad(cr[0], wt[0], P[P_COND2B + c])));
        }
        if (r < TM) v += P[P_CPOS + r * D + c];
        LSM[e] = convert_half(v);
    }
    /* x embedding: this work-group's column half; with skipmem every column (both work-groups write identical values),
     * so LayerNorm 1 needs no device barrier and the first one comes after layer 0's qkv */
    for (int e = lid; e < (skipmem ? T * D : T * 128); e += LS) {
        int r = skipmem ? e / D : e / 128, c = skipmem ? e % D : w * 128 + e % 128;
        __global const float *wt = P + P_INWT + c;
        float a = P[P_INB + c];
        for (int k = 0; k < 12; k++) a = mad(xin[r * 12 + k], wt[k * D], a);
        X[r * D + c] = a + P[P_POS + r * D + c];
    }
    LBAR();
    PH();

    if (skipmem) {
        /* memory path hoisted (action steps after the first): MKV rows 1..16 (cond) are this window's, row 0 (temb) was
         * written by k_glue from the per-step table; only the x embedding above is new (no device barrier here) */
        if (MTrow) {                    /* memory row 0 (temb) of this step, all layers (both work-groups write the same) */
            __global half *MKVw = (__global half *)(S + S_MKV);
            for (int j = lid; j < 6 * 512; j += LS) MKVw[(j / 512) * TM * 512 + j % 512] = MTrow[j];
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    } else {
    /* P1: enc1 (N 1024, this work-group's 512 columns), Mish -> LBIG [20][512] */
    for (int t = lid; t < 5 * 128; t += LS) {
        int rg = t / 128, cl = t % 128, n4 = w * 128 + cl;
        float4 c0, c1, c2, c3;
        tile44(LSM + rg * 4 * D, D, W, 0, 3072, 256, n4, 0, 32, &c0, &c1, &c2, &c3);
        float4 bb = vload4(n4, P + P_ENC1B);
        __global float4 *o = (__global float4 *)(ACT + rg * 4 * 512) + cl;
        o[0] = c0 + bb; o[128] = c1 + bb; o[256] = c2 + bb; o[384] = c3 + bb;
    }
    ACT_PASS(mish4, ACT, LBIG, MR * 128)
    PH();
    /* P2: enc2 partial over this work-group's k half (k 512 w ..), all 256 columns -> PART[w] */
    for (int t = lid; t < 5 * 64; t += LS) {
        int rg = t / 64, n4 = t % 64;
        float4 c0, c1, c2, c3;
        tile44(LBIG + rg * 4 * 512, 512, W, 0, 3072 + BH, 64, n4, w * 256, 64, &c0, &c1, &c2, &c3);
        __global float4 *o = (__global float4 *)(PART + w * MR * D + rg * 4 * D) + n4;
        o[0] = c0; o[64] = c1; o[128] = c2; o[192] = c3;
    }
    gbar(bar, &gen);
    PH();
    /* P3: memory = part0 + part1 + bias -> LSM (half) */
    for (int e = lid; e < MR * D; e += LS)
        LSM[e] = convert_half(PART[e] + PART[MR * D + e] + P[P_ENC2B + e % D]);
    LBAR();
    PH();
    /* P4: cross-attention k / v of all 6 layers -> MKV (half, rows < 17); this work-group's 256 of each layer's 512 */
    for (int t = lid; t < 6 * 5 * 64; t += LS) {
        int l = t / 320, rg = (t / 64) % 5, cl = t % 64, n4 = w * 64 + cl;
        float4 c0, c1, c2, c3;
        tile44(LSM + rg * 4 * D, D, W, 128, 512 * l + BH, 128, n4, 0, 32, &c0, &c1, &c2, &c3);
        float4 bb = vload4(n4, P + P_LAYERS + l * PL_STRIDE + PL_KVB);
        __global half *o = MKV + l * TM * 512 + rg * 4 * 512 + n4 * 4;
        int r0 = rg * 4;
        vstore4(convert_half4(c0 + bb), 0, o);
        if (r0 + 1 < TM) vstore4(convert_half4(c1 + bb), 0, o + 512);
        if (r0 + 2 < TM) vstore4(convert_half4(c2 + bb), 0, o + 1024);
        if (r0 + 3 < TM) vstore4(convert_half4(c3 + bb), 0, o + 1536);
    }
    /* (MKV is read after the next device barrier) */

    }
    for (int l = 0; l < 6; l++) {
        __global const float *PL = P + P_LAYERS + l * PL_STRIDE;
        const int y = 512 * l;
        /* LN1 (layer 0: X; later: X + pending linear2 partials + bias, written back) -> LSM */
        X = S + S_X + (l & 1) * T * D;
        if (l == 0) layernorm(X, 0, 0, 0, 0, PL + PL_N1G, PL + PL_N1B, LSM, red);
        else layernorm(S + S_X + ((l - 1) & 1) * T * D, PART, PART + MR * D, PL - PL_STRIDE + PL_F2B, X, PL + PL_N1G, PL + PL_N1B, LSM, red);
        PH();
        /* qkv (N 768; this work-group's 384 columns) -> QKV half */
        for (int t = lid; t < 4 * 96; t += LS) {
            int rg = t / 96, n4 = w * 96 + t % 96;
            float4 c0, c1, c2, c3;
            tile44(LSM + rg * 4 * D, D, W, 0, y, 192, n4, 0, 32, &c0, &c1, &c2, &c3);
            float4 bb = vload4(n4, PL + PL_QKVB);
            __global half *o = QKV + rg * 4 * 768 + n4 * 4;
            vstore4(convert_half4(c0 + bb), 0, o); vstore4(convert_half4(c1 + bb), 0, o + 768);
            vstore4(convert_half4(c2 + bb), 0, o + 1536); vstore4(convert_half4(c3 + bb), 0, o + 2304);
        }
        gbar(bar, &gen);
        PH();
        attention(QKV, 768, QKV + 256, QKV + 512, 768, T, P + P_TMASK, LSM, LBIG);
        LBAR();
        PH();
        /* sa_o: this work-group's 128 columns, split-K 2 within the work-group; + bias + residual -> X */
#define OPROJ(XO, BOFF, AL)                                                                                           \
        {                                                                                                             \
            int ks = lid >> 7, rg = (lid >> 5) & 3, cl = lid & 31, n4 = w * 32 + cl;                                  \
            float4 c0, c1, c2, c3;                                                                                    \
            tile44(AL + rg * 4 * D + ks * 128, D, W, XO, y + (BOFF), 64, n4, ks * 64, 16, &c0, &c1, &c2, &c3);        \
            if (ks) { __local float4 *lp = LP + (lid & 127) * 4; lp[0] = c0; lp[1] = c1; lp[2] = c2; lp[3] = c3; }   \
            LBAR();                                                                                                   \
            if (!ks) {                                                                                                \
                __local float4 *lp = LP + lid * 4;                                                                    \
                float4 bb = vload4(n4, PL + (BIAS));                                                                  \
                __global float4 *xo = (__global float4 *)(X + rg * 4 * D) + n4;                                       \
                xo[0] += c0 + lp[0] + bb; xo[64] += c1 + lp[1] + bb; xo[128] += c2 + lp[2] + bb; xo[192] += c3 + lp[3] + bb; \
            }                                                                                                         \
        }
#define BIAS PL_SAOB
        OPROJ(192, 0, LSM)
#undef BIAS
        gbar(bar, &gen);
        PH();
        /* LN2 -> LSM; ca_q (this work-group's 128 columns, split-K 2) -> CQ half */
        layernorm(X, 0, 0, 0, 0, PL + PL_N2G, PL + PL_N2B, LSM, red);
        PH();
        {
            int ks = lid >> 7, rg = (lid >> 5) & 3, cl = lid & 31, n4 = w * 32 + cl;
            float4 c0, c1, c2, c3;
            tile44(LSM + rg * 4 * D + ks * 128, D, W, 0, y + BH, 64, n4, ks * 64, 16, &c0, &c1, &c2, &c3);
            if (ks) { __local float4 *lp = LP + (lid & 127) * 4; lp[0] = c0; lp[1] = c1; lp[2] = c2; lp[3] = c3; }
            LBAR();
            if (!ks) {
                __local float4 *lp = LP + lid * 4;
                float4 bb = vload4(n4, PL + PL_CAQB);
                __global half *o = CQ + rg * 4 * D + n4 * 4;
                vstore4(convert_half4(c0 + lp[0] + bb), 0, o); vstore4(convert_half4(c1 + lp[1] + bb), 0, o + D);
                vstore4(convert_half4(c2 + lp[2] + bb), 0, o + 2 * D); vstore4(convert_half4(c3 + lp[3] + bb), 0, o + 3 * D);
            }
        }
        gbar(bar, &gen);
        PH();
        attention(CQ, D, MKV + l * TM * 512, MKV + l * TM * 512 + 256, 512, TM, P + P_MMASK, LSM, LBIG);
        LBAR();
        PH();
#define BIAS PL_CAOB
        OPROJ(64, BH, LSM)
#undef BIAS
        gbar(bar, &gen);
        PH();
        /* LN3 -> LSM; linear1 (this work-group's 512 columns) + GELU -> LBIG [16][512] */
        layernorm(X, 0, 0, 0, 0, PL + PL_N3G, PL + PL_N3B, LSM, red);
        PH();
        for (int t = lid; t < 4 * 128; t += LS) {
            int rg = t / 128, cl = t % 128, n4 = w * 128 + cl;
            float4 c0, c1, c2, c3;
            tile44(LSM + rg * 4 * D, D, W, 0, y + 2 * BH, 256, n4, 0, 32, &c0, &c1, &c2, &c3);
            float4 bb = vload4(n4, PL + PL_F1B);
            __global float4 *o = (__global float4 *)(ACT + rg * 4 * 512) + cl;
            o[0] = c0 + bb; o[128] = c1 + bb; o[256] = c2 + bb; o[384] = c3 + bb;
        }
        ACT_PASS(gelu4, ACT, LBIG, T * 128)
        PH();
        /* linear2 partial over this work-group's k half -> PART[w] (added in the next LayerNorm) */
        {
            int rg = lid >> 6, n4 = lid & 63;
            float4 c0, c1, c2, c3;
            tile44(LBIG + rg * 4 * 512, 512, W, 0, y + 3 * BH, 64, n4, w * 256, 64, &c0, &c1, &c2, &c3);
            __global float4 *o = (__global float4 *)(PART + w * MR * D + rg * 4 * D) + n4;
            o[0] = c0; o[64] = c1; o[128] = c2; o[192] = c3;
        }
        gbar(bar, &gen);
        PH();
    }
    /* ln_f (pending residual of layer 5) -> LSM; head 256 -> 12 (fp32 weights) by work-group 0 */
    {
        __global const float *PL5 = P + P_LAYERS + 5 * PL_STRIDE;
        layernorm(S + S_X + T * D, PART, PART + MR * D, PL5 + PL_F2B, 0, P + P_LNFG, P + P_LNFB, LSM, red);
        PH();
    }
    if (w == 0 && lid < T * 12) {
        int r = lid / 12, c = lid % 12;
        __global const float *wr = P + P_HEADW + c * D;
        float a = 0;
        for (int k = 0; k < D; k += 8) {
            float8 xv = convert_float8(vload8(0, LSM + r * D + k));
            float8 p = xv * vload8(0, wr + k);
            float4 p4 = p.lo + p.hi;
            a += (p4.x + p4.y) + (p4.z + p4.w);
        }
        S[S_EPS + r * 12 + c] = a + P[P_HEADB + c];
    }
    *gen_ = gen;
}

__kernel __attribute__((reqd_work_group_size(LS, 1, 1)))
void dlm_step(__read_only image2d_t W, __global const float *P, __global float *S, __global const float *I,
              __global float *O, volatile __global atomic_int *bar, int gbase, int stop, int mode, __global const half *MT,
              int mtrow)
{
    __local half LBIG[MR * 512];            /* 20 KB */
    __local half LSM[MR * D];               /* 10 KB */
    __local float red[LS];
    int gen = gbase, lid = get_local_id(0);
    step_body(W, P, S, I, I + 192, I + 448, bar, &gen, LBIG, LSM, red, stop, mode, MT ? MT + mtrow * 6 * 512 : 0);
    if (get_group_id(0) == 0 && lid < T * 12) O[lid] = S[S_EPS + lid];
    if (get_group_id(0) == 0 && lid == 0) { O[T * 12] = as_float(gen); O[T * 12 + 1] = as_float(atomic_load_explicit(bar + 1, memory_order_relaxed, memory_scope_device)); }
}

/* ---- DDPM glue between two dlm_step launches (the action path chains dlm_step + k_glue per step: dlm_step's binary is
 * the reliably co-resident one). eps = O[0..191] (dlm_step's output), x = I[0..191]: x0 = clamp((x - c1 eps) / c2, -1, 1);
 * x = c3 x0 + c4 x (+ c5 noise_s) -> I[0..191] and O[0..191]; the next step's temb row (tembs[sch[s+1].t]) -> I[192..447]. ---- */
__kernel void k_glue(__global float *I, __global float *O, __global const float *win, __global const float *sch,
                     __global const float *tembs, int s, int steps, __global float *S, __global const half *MT)
{
    int i = get_global_id(0);
    __global const float *c = sch + s * 6;
    if (i < T * 12) {
        float x = I[i], e = O[i];
        float x0 = (x - c[1] * e) / c[2];
        x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
        float m = c[3] * x0 + c[4] * x;
        if (c[5] > 0) m = m + c[5] * win[360 + 192 + s * 192 + i];
        I[i] = m; O[i] = m;
    }
    if (s + 1 < steps && i < D) I[192 + i] = tembs[(int)sch[(s + 1) * 6] * D + i];
    if (s + 1 < steps && MT) {                               /* memory row 0 (temb) of step s+1, all layers */
        __global half *MKV = (__global half *)(S + S_MKV);
        for (int j = i; j < 6 * 512; j += get_global_size(0)) MKV[(j / 512) * TM * 512 + j % 512] = MT[(s + 1) * 6 * 512 + j];
    }
}

/* ---- one 50 Hz action, or a range of its steps: DDPM steps s0 .. s1-1 with the glue of `htp ddpm` (htp_main.c cmd_ddpm)
 * in work-group 0: x0 = clamp((x - c1 eps) / c2, -1, 1); x = c3 x0 + c4 x (+ c5 noise_s). sch: per step t, c1..c5 (fp32);
 * tembs: the timestep embedding table; win: one window record cond [360] | x [192] | noise [steps][192]. The current x
 * lives in S + S_XACT between launches (init = 1: start from the window's x). O: x after step s1-1 [192] + gen + flag. ---- */
__kernel __attribute__((reqd_work_group_size(LS, 1, 1)))
void dlm_action(__read_only image2d_t W, __global const float *P, __global float *S, __global const float *win,
                __global const float *sch, __global const float *tembs, int s0, int s1, int init, __global float *O,
                volatile __global atomic_int *bar, int gbase)
{
    __local half LBIG[MR * 512];
    __local half LSM[MR * D];
    __local float red[LS];
    int gen = gbase, lid = get_local_id(0);
    __global float *xs = S + S_XACT;
    if (init) {
        if (get_group_id(0) == 0 && lid < T * 12) xs[lid] = win[360 + lid];
        gbar(bar, &gen);
    }
    for (int s = s0; s < s1; s++) {
        __global const float *c = sch + s * 6;
        step_body(W, P, S, xs, tembs + (int)c[0] * D, win, bar, &gen, LBIG, LSM, red, 0, 0, 0);
        if (get_group_id(0) == 0 && lid < T * 12) {          /* same fibre wrote eps[lid] */
            float x = xs[lid], e = S[S_EPS + lid];
            float x0 = (x - c[1] * e) / c[2];
            x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
            float m = c[3] * x0 + c[4] * x;
            if (c[5] > 0) m = m + c[5] * win[360 + 192 + s * 192 + lid];
            xs[lid] = m;
        }
        gbar(bar, &gen);
    }
    if (get_group_id(0) == 0 && lid < T * 12) O[lid] = xs[lid];
    if (get_group_id(0) == 0 && lid == 0) { O[T * 12] = as_float(gen); O[T * 12 + 1] = as_float(atomic_load_explicit(bar + 1, memory_order_relaxed, memory_scope_device)); }
}
