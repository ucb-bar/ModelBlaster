/* dlm16m.cl: the DiffuseLoco student (Kris's dlm.onnx) on the Adreno 623 as a short sequence of multi-work-group kernels
 * in one in-order queue (53 per eps step). No cross-work-group synchronisation: every kernel boundary is the queue's.
 * (The single persistent launch of dlm16.cl needs its two work-groups co-resident on the two halves of the SP, which the
 * driver does not guarantee: under the default GPU governor some launches serialised them and the device barrier stalled.)
 * Numerics: fp16 weights (image), fp16 GEMM inputs, fp32 products and accumulation (one RNE rounding per fp16 store),
 * fp32 residual stream, LayerNorm, softmax, GELU, Mish (Softplus = log1p(exp(x)), no threshold) and biases.
 * Weight layout: scripts/export_dlm16.py; offsets P_*, PL_* come from the weight file as -D. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define D 256
#define T 16
#define TM 17
#define MR 20
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#define TX(x, y) as_half8(read_imageui(W, smp, (int2)(x, y)))
#define MAD4(s, w, acc) acc = mad((float4)(s), w, acc)

/* ---- embeddings: memory input [temb; cond_obs_emb(8); cond_obs_emb_2(8)] + cond_pos -> MEMIN half [20][256] (rows 17..19
 * zero); x tokens: X = input_emb(x) + pos -> fp32 [16][256]. One fibre per output element (36 x 256 fibres). ---- */
__kernel void k_embed(__global const float *P, __global const float *xb, int xoff, __global const float *tb, int toff,
                      __global const float *cb, int coff, __global half *MEMIN, __global float *X)
{
    __global const float *xin = xb + xoff, *temb = tb + toff, *cond = cb + coff;
    int e = get_global_id(0);
    if (e < MR * D) {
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
        MEMIN[e] = convert_half(v);
    } else if (e < MR * D + T * D) {
        e -= MR * D;
        int r = e / D, c = e % D;
        __global const float *wt = P + P_INWT + c;
        float a = P[P_INB + c];
        for (int k = 0; k < 12; k++) a = mad(xin[r * 12 + k], wt[k * D], a);
        X[e] = a + P[P_POS + e];
    }
}

/* ---- GEMM: C[M][N] = A[M][K] W^T (+ epilogue), M = 4 * NRG rows (16 or 20; rows >= m masked on store).
 * Work-group = NRG row groups x CGW column groups of 4 x KS k-splits (local size NRG * CGW * KS); work-group index =
 * cb + NCB * kc (cb: column block of CGW * 4 columns; kc: one of NKC k-chunks of K / NKC, cross-work-group split-K, partials
 * to global). Each work-group stages its A rows x k-chunk in local memory as half, through the prologue `am`:
 *   AM_H  0: half A [MR][lda] (global) at column a_off + chunk
 *   AM_LN 1: LayerNorm of x (+ sum of npend partials `pend` + P[pb_off..]) with gamma / beta at P[g_off..] / P[be_off..]
 *            (K = 256, NKC = 1, 16 rows); work-group 0 also writes the summed row values to xw (residual stream; xw != x)
 *   AM_PS 2: sum of npart fp32 partials `pend` [npart][MR][256] + P[pb_off..] (the memory after enc2), K = 256
 * Weights: matrix at (x0, y0) of the image, N4 texel columns per 256-k quarter (export_dlm16.py).
 * Epilogue `em`: EM_H 0 half(acc + b) -> out [.][ldo]; EM_MISH 1 / EM_GELU 2 half(act(acc + b)); EM_RES 3 xres[r][n] += acc + b
 * (fp32); EM_PART 4 fp32 acc -> part + kc * MR * 256 (no bias). ---- */
#define AM_H 0
#define AM_LN 1
#define AM_PS 2
#define EM_H 0
#define EM_MISH 1
#define EM_GELU 2
#define EM_RES 3
#define EM_PART 4
static inline float4 mish4(float4 x) { return x * tanh(log1p(exp(x))); }
static inline float4 gelu4(float4 x) { return x * (erf(x / 1.4142135381698608f) + 1.0f) * 0.5f; }

__kernel void k_gemm(__read_only image2d_t W, int x0, int y0, int N4, int K, int NRG, int CGW, int KS, int NCB, int NKC, int m,
                     int am, __global const half *A, int lda, int a_off,
                     __global const float *x, __global const float *pend, int npend, __global const float *P, int pb_off,
                     int g_off, int be_off, __global float *xw, int npart,
                     int em, int b_off, __global half *outh, int ldo, int o_off, __global float *xres, __global float *part)
{
    __global const float *pendb = P + pb_off, *gam = P + g_off, *bet = P + be_off, *bias = P + b_off, *ps = pend;
    __local half LA[MR * 512];                  /* A rows x k-chunk (<= 512) */
    __local float4 LR[512];                     /* in-work-group split-K partial tiles (8 KB) */
    __local float red[2][16][17];
    const int lid = get_local_id(0), ls = get_local_size(0), wg = get_group_id(0);
    const int cb = wg % NCB, kc = wg / NCB, KC = K / NKC, M = NRG * 4;

    /* ---- prologue: A -> LA [M][KC] half ---- */
    if (am == AM_H) {
        for (int i = lid; i < M * KC / 8; i += ls) {
            int r = i / (KC / 8), k8 = i % (KC / 8);
            vstore8(vload8(0, A + r * lda + a_off + kc * KC + k8 * 8), 0, LA + r * KC + k8 * 8);
        }
    } else if (am == AM_PS) {
        for (int i = lid; i < M * D / 4; i += ls) {
            int r = i / (D / 4), c4 = i % (D / 4);
            float4 s = vload4(c4, pendb);                       /* the enc2 bias */
            for (int p = 0; p < npart; p++) s += vload4(i, ps + p * MR * D);
            vstore4(convert_half4(s), 0, LA + r * D + c4 * 4);
        }
    } else {                                    /* AM_LN: 16 rows, ls / 16 fibres per row */
        const int fpr = ls / 16, r = lid / fpr, j = lid % fpr, cpf = D / fpr;      /* columns per fibre (multiple of 4) */
        float s = 0;
        for (int c = j * cpf; c < (j + 1) * cpf; c += 4) {
            float4 v = vload4(0, x + r * D + c);
            for (int p = 0; p < npend; p++) v += vload4(0, pend + p * MR * D + r * D + c);
            if (npend) v += vload4(0, pendb + c);
            if (xw && wg == 0) vstore4(v, 0, xw + r * D + c);
            s += (v.x + v.y) + (v.z + v.w);
        }
        /* per-row reduction over the row's fpr fibres (fpr <= 16) */
        red[0][r][j] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float mean = 0;
        for (int i = 0; i < fpr; i++) mean += red[0][r][i];
        mean *= (1.0f / D);
        float q = 0;
        for (int c = j * cpf; c < (j + 1) * cpf; c += 4) {
            float4 v = vload4(0, x + r * D + c);
            for (int p = 0; p < npend; p++) v += vload4(0, pend + p * MR * D + r * D + c);
            if (npend) v += vload4(0, pendb + c);
            float4 d = v - mean;
            q += (d.x * d.x + d.y * d.y) + (d.z * d.z + d.w * d.w);
        }
        red[1][r][j] = q;
        barrier(CLK_LOCAL_MEM_FENCE);
        float var = 0;
        for (int i = 0; i < fpr; i++) var += red[1][r][i];
        float rs = 1.0f / sqrt(var * (1.0f / D) + 9.999999747378752e-06f);
        for (int c = j * cpf; c < (j + 1) * cpf; c += 4) {
            float4 v = vload4(0, x + r * D + c);
            for (int p = 0; p < npend; p++) v += vload4(0, pend + p * MR * D + r * D + c);
            if (npend) v += vload4(0, pendb + c);
            vstore4(convert_half4((v - mean) * rs * vload4(0, gam + c) + vload4(0, bet + c)), 0, LA + r * D + c);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    /* ---- tiles: fibre (ks, rg, cgl) ---- */
    const int tpk = NRG * CGW;                  /* tiles per k-split */
    for (int t = lid; t < tpk * KS; t += ls) {
        const int ks = t / tpk, rr = t % tpk, rg = rr / CGW, cgl = rr % CGW, n4 = cb * CGW + cgl;
        const int KSP = KC / KS, kp0 = (kc * KC + ks * KSP) / 2, nkb = KSP / 8;
        __local const half *a = LA + rg * 4 * KC + ks * KSP;
        float4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int kb = 0; kb < nkb; kb++) {
            int kp = kp0 + kb * 4, xx = x0 + n4 + (kp >> 7) * N4, yy = y0 + (kp & 127);
            float8 w0 = convert_float8(TX(xx, yy)), w1 = convert_float8(TX(xx, yy + 1));
            float8 w2 = convert_float8(TX(xx, yy + 2)), w3 = convert_float8(TX(xx, yy + 3));
#define ROWT(r, C) { float8 v = convert_float8(vload8(kb, a + (r) * KC)); \
    MAD4(v.s0, w0.lo, C); MAD4(v.s1, w0.hi, C); MAD4(v.s2, w1.lo, C); MAD4(v.s3, w1.hi, C); \
    MAD4(v.s4, w2.lo, C); MAD4(v.s5, w2.hi, C); MAD4(v.s6, w3.lo, C); MAD4(v.s7, w3.hi, C); }
            ROWT(0, c0) ROWT(1, c1) ROWT(2, c2) ROWT(3, c3)
        }
        /* in-work-group split-K: k-splits 1.. park their tiles, split 0 sums (fixed order) and stores */
        if (KS > 1) {
            if (ks) { __local float4 *lp = LR + ((ks - 1) * tpk + rr) * 4; lp[0] = c0; lp[1] = c1; lp[2] = c2; lp[3] = c3; }
        }
        if (KS > 1) barrier(CLK_LOCAL_MEM_FENCE);            /* (KS > 1 => tpk * KS == ls: one tile per fibre) */
        if (ks) continue;
        for (int s = 1; s < KS; s++) {
            __local float4 *lp = LR + ((s - 1) * tpk + rr) * 4;
            c0 += lp[0]; c1 += lp[1]; c2 += lp[2]; c3 += lp[3];
        }
        const int r0 = rg * 4, n = n4 * 4;
        if (em == EM_PART) {
            __global float4 *o = (__global float4 *)(part + kc * MR * D + r0 * D + n);
            o[0] = c0; o[D / 4] = c1; o[D / 2] = c2; o[3 * D / 4] = c3;
            continue;
        }
        float4 bb = vload4(n4, bias);
        c0 += bb; c1 += bb; c2 += bb; c3 += bb;
        if (em == EM_RES) {
            __global float4 *o = (__global float4 *)(xres + r0 * D + n);
            o[0] += c0; o[D / 4] += c1; o[D / 2] += c2; o[3 * D / 4] += c3;
            continue;
        }
        if (em == EM_MISH) { c0 = mish4(c0); c1 = mish4(c1); c2 = mish4(c2); c3 = mish4(c3); }
        else if (em == EM_GELU) { c0 = gelu4(c0); c1 = gelu4(c1); c2 = gelu4(c2); c3 = gelu4(c3); }
        __global half *o = outh + r0 * ldo + o_off + n;
        if (r0 < m) vstore4(convert_half4(c0), 0, o);
        if (r0 + 1 < m) vstore4(convert_half4(c1), 0, o + ldo);
        if (r0 + 2 < m) vstore4(convert_half4(c2), 0, o + 2 * ldo);
        if (r0 + 3 < m) vstore4(convert_half4(c3), 0, o + 3 * ldo);
    }
}

/* ---- attention, one work-group per head (8 work-groups x 32 fibres): K, V of the head staged in local memory.
 * q half [16][qs] at column h*32; k, v half rows of stride ks; nk keys; mask [16][nk]; out half [16][256].
 * Fibre: query lid / 2, output dims 16 * (lid % 2) .. +16. fp32 scores, online softmax. ---- */
__kernel void k_attn(__global const half *qb, int qoff, int qs, __global const half *kb, int koff, __global const half *vb, int voff,
                     int ks, int nk, __global const float *P, int moff, __global half *out)
{
    __global const half *q = qb + qoff, *k = kb + koff, *v = vb + voff;
    __global const float *mask = P + moff;
    __local half LK[TM * 32], LV[TM * 32];
    const int h = get_group_id(0), lid = get_local_id(0), qi = lid >> 1, dh = lid & 1;
    for (int i = lid; i < nk * 4; i += 32) {
        int j = i >> 2, p = i & 3;
        vstore8(vload8(0, k + j * ks + h * 32 + p * 8), 0, LK + j * 32 + p * 8);
        vstore8(vload8(0, v + j * ks + h * 32 + p * 8), 0, LV + j * 32 + p * 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const half *qr = q + qi * qs + h * 32;
    float8 q0 = convert_float8(vload8(0, qr)), q1 = convert_float8(vload8(1, qr));
    float8 q2 = convert_float8(vload8(2, qr)), q3 = convert_float8(vload8(3, qr));
    float m = -INFINITY, z = 0;
    float8 o0 = 0, o1 = 0;
    for (int j = 0; j < nk; j++) {
        __local const half *kr = LK + j * 32, *vr = LV + j * 32 + dh * 16;
        float8 a = q0 * convert_float8(vload8(0, kr)) + q1 * convert_float8(vload8(1, kr));
        a += q2 * convert_float8(vload8(2, kr)) + q3 * convert_float8(vload8(3, kr));
        float4 a4 = a.lo + a.hi;
        float sj = ((a4.x + a4.y) + (a4.z + a4.w)) * 0.17677669529663687f + mask[qi * nk + j];
        float mn = fmax(m, sj);
        if (mn == -INFINITY) continue;
        float sc = exp(m - mn), p = exp(sj - mn);
        z = z * sc + p;
        o0 = mad((float8)p, convert_float8(vload8(0, vr)), o0 * sc);
        o1 = mad((float8)p, convert_float8(vload8(1, vr)), o1 * sc);
        m = mn;
    }
    float iz = 1.0f / z;
    vstore8(convert_half8(o0 * iz), 0, out + qi * D + h * 32 + dh * 16);
    vstore8(convert_half8(o1 * iz), 0, out + qi * D + h * 32 + dh * 16 + 8);
}

/* ---- ln_f (x + linear2 partials + bias) + head 256 -> 12 (fp32 weights) -> eps; with glue != 0 also the DDPM update of
 * `htp ddpm` on the device x (xs): x0 = clamp((x - c1 eps) / c2, -1, 1); x = c3 x0 + c4 x (+ c5 noise). One work-group of
 * 256. out: eps (glue 0) or the new x (glue 1) [192]. ---- */
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void k_head(__global const float *P, __global const float *x, __global const float *pend, int npend, int pb_off,
            __global float *out, int glue, __global float *xs, __global const float *sch, int step, __global const float *win)
{
    __global const float *pendb = P + pb_off, *c = sch + step * 6, *noise = win + 360 + 192 + step * 192;
    __local half LN[T * D];
    __local float red[256];
    const int lid = get_local_id(0), r = lid >> 4, c4 = (lid & 15) * 4;
    float4 v[4];
    float s = 0;
    for (int i = 0; i < 4; i++) {
        int col = c4 * 4 + i * 4;
        float4 a = vload4(0, x + r * D + col);
        for (int p = 0; p < npend; p++) a += vload4(0, pend + p * MR * D + r * D + col);
        a += vload4(0, pendb + col);
        v[i] = a; s += (a.x + a.y) + (a.z + a.w);
    }
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0;
    for (int i = 0; i < 16; i++) mean += red[(r << 4) + i];
    mean *= (1.0f / D);
    float q = 0;
    for (int i = 0; i < 4; i++) { float4 d = v[i] - mean; q += (d.x * d.x + d.y * d.y) + (d.z * d.z + d.w * d.w); }
    barrier(CLK_LOCAL_MEM_FENCE); red[lid] = q; barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0;
    for (int i = 0; i < 16; i++) var += red[(r << 4) + i];
    float rs = 1.0f / sqrt(var * (1.0f / D) + 9.999999747378752e-06f);
    for (int i = 0; i < 4; i++) {
        int col = c4 * 4 + i * 4;
        vstore4(convert_half4((v[i] - mean) * rs * vload4(0, P + P_LNFG + col) + vload4(0, P + P_LNFB + col)), 0, LN + r * D + col);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < T * 12) {
        int rr = lid / 12, cc = lid % 12;
        __global const float *wr = P + P_HEADW + cc * D;
        float a = 0;
        for (int k = 0; k < D; k += 8) {
            float8 p = convert_float8(vload8(0, LN + rr * D + k)) * vload8(0, wr + k);
            float4 p4 = p.lo + p.hi;
            a += (p4.x + p4.y) + (p4.z + p4.w);
        }
        float e = a + P[P_HEADB + cc];
        if (!glue) { out[lid] = e; return; }
        float xv = xs[lid];
        float x0 = (xv - c[1] * e) / c[2];
        x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
        float mm = c[3] * x0 + c[4] * xv;
        if (c[5] > 0) mm = mm + c[5] * noise[lid];
        xs[lid] = mm;
        out[lid] = mm;
    }
}

/* ---- action start: the device x <- the window's x ---- */
__kernel void k_xinit(__global const float *win, __global float *xs)
{
    int i = get_global_id(0);
    if (i < T * 12) xs[i] = win[360 + i];
}
