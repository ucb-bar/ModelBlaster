/* aocl kernel table: one prepare function per op kind (the counterpart of harness_k3ir's k3_opt_prepare /
 * k3_f16_prepare). A prepare function picks the kernel variant (program defines from the op's tensor dtypes), packs
 * the op's weights into the layout the kernel reads, sets every kernel argument once and records the NDRanges;
 * running the op is then only clEnqueueNDRangeKernel on the recorded kernels (aocl_rt.c aocl_enqueue_ops).
 * Returning 0 leaves the op to the reference C kernel (CPU fallback). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aocl.h"

#define P(i) (op->ip[i])

static const char *ty(int dt) { return dt == DT_F16 ? "half" : dt == DT_F32 ? "float" : dt == DT_I8 ? "char" : "int"; }
static const char *tin(aocl_graph *G, k3_op *op, int j) { return ty(G->g.t[op->in[j]].dtype); }
static const char *tout(aocl_graph *G, k3_op *op, int j) { return ty(G->g.t[op->out[j]].dtype); }
static int wf16(k3_op *op, int j) { return (int)((op->ip[K3_IP_WF16] >> j) & 1); }
static int isfloat(aocl_graph *G, int id) { int d = G->g.t[id].dtype; return d == DT_F16 || d == DT_F32; }
static size_t tb(aocl_graph *G, int id) { return aocl_tbytes(G, id); }

/* "-DT0=half -DT1=float -DU0=half ..." for the op's float operands */
static void iodefs(aocl_graph *G, k3_op *op, char *d, size_t n)
{
    size_t p = 0;
    d[0] = 0;
    for (int j = 0; j < op->nin && j < 4; j++) p += snprintf(d + p, n - p, "-DT%d=%s ", j, tin(G, op, j));
    for (int j = 0; j < op->nout && j < 3; j++) p += snprintf(d + p, n - p, "-DU%d=%s ", j, tout(G, op, j));
}

static float wget(aocl_graph *G, k3_op *op, int j, int64_t i)
{
    const uint8_t *h = G->wh + op->w[j];
    if (wf16(op, j)) return (float)((const _Float16 *)h)[i];
    return ((const float *)h)[i];
}

/* bias j of n values as a zero-padded float SVM array of np values (zeros when the op has none) */
static float *bias_pad(aocl_graph *G, aocl_op *o, k3_op *op, int j, int n, int np)
{
    float *b = calloc((size_t)np + 16, sizeof(float));
    if (j >= 0 && op->w[j] >= 0)
        for (int i = 0; i < n; i++) b[i] = wget(G, op, j, i);
    float *d = aocl_svm(((size_t)np + 16) * sizeof(float));
    aocl_svm_write(d, b, ((size_t)np + 16) * sizeof(float));
    free(b);
    for (int s = 0; s < 4; s++) if (!o->own[s]) { o->own[s] = d; break; }
    return d;
}

/* weights w[N][K] (weight j, f16 or f32) -> wt[K][Np] in the weight's own type */
static void *pack_kn(aocl_graph *G, aocl_op *o, k3_op *op, int j, int N, int K, int Np, int transposed_src)
{
    const int h = wf16(op, j);
    const size_t es = h ? 2 : 4, bytes = (size_t)K * Np * es + 64;
    uint8_t *t = calloc(1, bytes);
    const uint8_t *src = G->wh + op->w[j];
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) {
            size_t si = transposed_src ? (size_t)k * N + n : (size_t)n * K + k;   /* transposed_src: src is [K][N] */
            memcpy(t + ((size_t)k * Np + n) * es, src + si * es, es);
        }
    void *d = aocl_svm(bytes);
    aocl_svm_write(d, t, bytes);
    free(t);
    for (int s = 0; s < 4; s++) if (!o->own[s]) { o->own[s] = d; break; }
    return d;
}

static size_t rup(size_t a, size_t b) { return (a + b - 1) / b * b; }


/* RGBA-float image of 8 halves per texel from a host [Kp][Np] half array (Np % 8 == 0): texel (n/8, k) */
static cl_mem img8(aocl_op *o, const uint16_t *bp, int Np, int Kp)
{
    if (Kp > 16384) {                                 /* fold: k -> texel (n/8 + (k >> 14) * Np/8, k & 16383) */
        const int nf = (Kp + 16383) / 16384, W = Np / 8;
        uint16_t *t = calloc((size_t)16384 * Np * nf, 2);
        for (int k = 0; k < Kp; k++)
            memcpy(t + ((size_t)(k & 16383) * nf * W + (size_t)(k >> 14) * W) * 8, bp + (size_t)k * Np, (size_t)Np * 2);
        cl_mem m = img8(o, t, Np * nf, 16384);
        free(t);
        return m;
    }
    cl_image_format fm = {CL_RGBA, CL_FLOAT};
    cl_image_desc ds;
    memset(&ds, 0, sizeof ds);
    ds.image_type = CL_MEM_OBJECT_IMAGE2D;
    ds.image_width = (size_t)Np / 8;
    ds.image_height = (size_t)Kp;
    cl_int e;
    cl_mem m = clCreateImage(aocl_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, (void *)bp, &e);
    if (e != CL_SUCCESS) { fprintf(stderr, "aocl: clCreateImage %dx%d: %d\n", Np / 8, Kp, e); exit(4); }
    if (!o->img[0]) o->img[0] = m; else o->img[1] = m;
    return m;
}
/* half weights -> host [Kp][Np] (zero padded): src(n, k) = src[n * sn + k * sk] */
static uint16_t *pack_h(const uint16_t *src, int N, int K, int Np, int Kp, long sn, long sk)
{
    uint16_t *t = calloc((size_t)Kp * Np, 2);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) t[(size_t)k * Np + n] = src[n * sn + k * sk];
    return t;
}
/* work-group shape of the 4 x 8 GEMM-tile kernels: 8 x 16 by default; for few row groups (small M) the x extent
 * grows so that a work-group still fills whole waves of 64 (8 x 4 = 32 fibres left half of every wave idle: gemm8
 * at M = 16 ran at 51 vs 118 GFLOP/s with 16 x 4) */
static void wg8x16(size_t *g, size_t *l)
{
    size_t l1 = 16, l0;
    if (g[0] < 8) {                                   /* narrow N: as before, 128 / g0 row groups */
        l[0] = g[0];
        l[1] = 128 / g[0] < g[1] ? 128 / g[0] : g[1];
        return;
    }
    while (l1 > 1 && l1 > g[1]) l1 >>= 1;
    l0 = 128 / l1;
    while (l0 > 8 && l0 / 2 >= g[0] && l0 * l1 > 64) l0 >>= 1;
    l[0] = l0;
    l[1] = l1;
}
static int g_nogemm8 = -1;
/* the gemm8 / gemv kernels for C = A W^T + bias with W given as half (n, k) -> src[n * sn + k * sk] */
static int gemm8_launch(aocl_graph *G, aocl_op *o, const void *A, const char *ta, const uint16_t *W, long sn, long sk,
                        const float *bias, void *C, const char *tc, int M, int K, int N, int lda, int ldc)
{
    if (g_nogemm8 < 0) g_nogemm8 = getenv("AOCL_NOGEMM8") ? atoi(getenv("AOCL_NOGEMM8")) : 0;
    if (g_nogemm8) return 0;
    const int Np = (int)rup(N, 8), Kp = (int)rup(K, 8);
    char d[256];
    if (M <= 4) {                                     /* bandwidth-bound few-row GEMM: split K over a work-group */
        uint16_t *t = calloc((size_t)Np * K * 1 + 8, 2);
        for (int nb = 0; nb < Np / 8; nb++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < 8; j++) {
                    int n = nb * 8 + j;
                    t[((size_t)nb * K + k) * 8 + j] = n < N ? W[n * sn + k * sk] : 0;
                }
        void *bp = aocl_svm((size_t)Np * K * 2 + 64);
        aocl_svm_write(bp, t, (size_t)Np * K * 2);
        free(t);
        for (int s = 0; s < 4; s++) if (!o->own[s]) { o->own[s] = bp; break; }
        int lw = K >= 4096 ? 256 : K >= 512 ? 128 : 64;
        snprintf(d, sizeof d, "-DT0=%s -DU0=%s -DLWS=%d", ta, tc, lw);
        cl_kernel k = aocl_kernel("gemv", "gemv", d);
        int a = 0;
        aocl_arg_ptr(k, a++, A);
        aocl_arg_ptr(k, a++, bp);
        aocl_arg_ptr(k, a++, C);
        aocl_arg_ptr(k, a++, bias);
        aocl_arg_i(k, a++, M);
        aocl_arg_i(k, a++, K);
        aocl_arg_i(k, a++, N);
        aocl_arg_i(k, a++, lda);
        aocl_arg_i(k, a++, ldc);
        size_t g = (size_t)(Np / 8) * lw, l = (size_t)lw;
        aocl_add(o, k, 1, &g, &l);
        o->impl = "gemv";
        o->flops += 2.0 * M * N * K;
        return 1;
    }
    if (Np / 8 * ((Kp + 16383) / 16384) > 16384) return 0;
    uint16_t *t = pack_h(W, N, K, Np, Kp, sn, sk);
    cl_mem img = img8(o, t, Np, Kp);
    free(t);
    snprintf(d, sizeof d, "-DT0=%s -DU0=%s", ta, tc);
    if (Kp > 16384) snprintf(d + strlen(d), sizeof d - strlen(d), " -DNXW=%d", Np / 8);
    {   /* pass 2: split-K when the plain launch has too few fibres to hide latency. Opt-in (AOCL_SPLITK=1): it cut the
         * student's GEMM time but the extra reduce dispatches cost more wall time (8.86 vs 8.31 ms per step) */
        static int nosk = -1;
        if (nosk < 0) nosk = !(getenv("AOCL_SPLITK") && atoi(getenv("AOCL_SPLITK")));
        const long base = (long)(Np / 8) * ((M + 3) / 4);
        int S = base >= 512 ? 1 : (int)(1024 / base);   /* < 8 waves of 64: latency-starved */
        if (S > 8) S = 8;
        while (S > 1 && Kp / S < 64) S--;
        if (!nosk && S > 1) {
            const int KS = (int)rup((Kp + S - 1) / S, 8);
            S = (Kp + KS - 1) / KS;
            float *pp = aocl_svm((size_t)S * M * Np * 4 + 64);
            for (int s = 0; s < 4; s++) if (!o->own[s]) { o->own[s] = pp; break; }
            cl_kernel k = aocl_kernel("gemm8", "gemm8sk", d);
            int a = 0;
            aocl_arg_ptr(k, a++, A);
            aocl_arg_mem(k, a++, img);
            aocl_arg_ptr(k, a++, pp);
            aocl_arg_i(k, a++, M);
            aocl_arg_i(k, a++, K);
            aocl_arg_i(k, a++, N);
            aocl_arg_i(k, a++, lda);
            aocl_arg_i(k, a++, Np);
            aocl_arg_i(k, a++, KS);
            size_t g[3] = {(size_t)Np / 8, (size_t)(M + 3) / 4, (size_t)S}, l[3] = {8, 16, 1};
            wg8x16(g, l);
            aocl_add(o, k, 3, g, l);
            cl_kernel kr = aocl_kernel("gemm8", "skred", d);
            a = 0;
            aocl_arg_ptr(kr, a++, pp);
            aocl_arg_ptr(kr, a++, C);
            aocl_arg_ptr(kr, a++, bias);
            aocl_arg_i(kr, a++, M);
            aocl_arg_i(kr, a++, N);
            aocl_arg_i(kr, a++, Np);
            aocl_arg_i(kr, a++, S);
            aocl_arg_i(kr, a++, ldc);
            size_t gr[2] = {(size_t)Np / 8, (size_t)M};
            aocl_add(o, kr, 2, gr, NULL);
            o->impl = "gemm8sk";
            o->flops += 2.0 * M * N * K;
            return 1;
        }
    }
    cl_kernel k = aocl_kernel("gemm8", "gemm8", d);
    int a = 0;
    aocl_arg_ptr(k, a++, A);
    aocl_arg_mem(k, a++, img);
    aocl_arg_ptr(k, a++, C);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_i(k, a++, M);
    aocl_arg_i(k, a++, K);
    aocl_arg_i(k, a++, N);
    aocl_arg_i(k, a++, lda);
    aocl_arg_i(k, a++, ldc);
    size_t g[2] = {(size_t)Np / 8, (size_t)(M + 3) / 4};
    size_t l[2] = {8, 16};
    wg8x16(g, l);
    aocl_add(o, k, 2, g, l);
    o->impl = "gemm8";
    o->flops += 2.0 * M * N * K;
    (void)G;
    return 1;
}

/* ---- elementwise ------------------------------------------------------------------------------------------- */
static int prep_ew1(aocl_graph *G, k3_op *op, aocl_op *o, int opc, int64_t n, float p0, float p1)
{
    if (!isfloat(G, op->in[0]) || !isfloat(G, op->out[0])) return 0;
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DOPC=%d", opc);
    cl_kernel k = aocl_kernel("ew1", "ew1", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 2, (int)n);
    aocl_arg_f(k, 3, p0);
    aocl_arg_f(k, 4, p1);
    size_t g = (size_t)(n + 3) / 4;
    aocl_add(o, k, 1, &g, NULL);
    o->impl = "ew1";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_ew2(aocl_graph *G, k3_op *op, aocl_op *o, int opc, int64_t n)
{
    for (int j = 0; j < 2; j++) if (!isfloat(G, op->in[j])) return 0;
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DOPC=%d", opc);
    cl_kernel k = aocl_kernel("ew2", "ew2", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->in[1]].data);
    aocl_arg_ptr(k, 2, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 3, (int)n);
    size_t g = (size_t)(n + 3) / 4;
    aocl_add(o, k, 1, &g, NULL);
    o->impl = "ew2";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
    return 1;
}

static int prep_ewise2(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t *d6 = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
    int opc = (int)P(0);
    if (opc < 0 || opc > 6) return 0;
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DOPC=%d", opc);
    cl_kernel k = aocl_kernel("ew2s", "ew2s", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->in[1]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    for (int i = 1; i < 6; i++) aocl_arg_i(k, a++, (int)d6[i]);
    for (int i = 0; i < 6; i++) aocl_arg_i(k, a++, (int)sa[i]);
    for (int i = 0; i < 6; i++) aocl_arg_i(k, a++, (int)sb[i]);
    aocl_arg_f(k, a++, (float)op->fp[0]);
    int64_t outer = d6[0] * d6[1] * d6[2] * d6[3] * d6[4];
    aocl_arg_i(k, a++, (int)outer);
    size_t g[2] = {(size_t)d6[5], (size_t)outer};
    size_t l[2] = {d6[5] >= 64 ? 64 : (size_t)d6[5], d6[5] >= 64 ? 1 : (64 / (size_t)d6[5] > 0 ? 64 / (size_t)d6[5] : 1)};
    aocl_add(o, k, 2, g, l);
    o->impl = "ew2s";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
    return 1;
}

static const char *etype(size_t es) { return es == 1 ? "uchar" : es == 2 ? "ushort" : "uint"; }

static int prep_scopy(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const size_t es = k3_esz(G->g.t[op->in[0]].dtype);
    char d[64];
    snprintf(d, sizeof d, "-DET=%s", etype(es));
    const int64_t *d6 = op->ip + 1, *s = op->ip + 7;
    if (d6[0] * d6[1] * d6[2] == 1 && s[4] == 1 && s[5] != 1 && d6[4] >= 8 && d6[5] >= 8 && !getenv("AOCL_NOTRANS")) {
        cl_kernel k = aocl_kernel("scopy", "trans", d);          /* vq-ports: tiled transpose (byte-identical copy) */
        int a = 0;
        aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        const int v[5] = {(int)P(0), (int)d6[4], (int)d6[5], (int)s[3], (int)s[5]};
        for (int i = 0; i < 5; i++) aocl_arg_i(k, a++, v[i]);
        size_t g[3] = {(size_t)(d6[4] + 15) / 16 * 16, (size_t)(d6[5] + 15) / 16 * 16, (size_t)d6[3]}, l[3] = {16, 16, 1};
        aocl_add(o, k, 3, g, l);
        o->impl = "trans";
        o->bytes = 2.0 * (double)tb(G, op->out[0]);
        return 1;
    }
    cl_kernel k = aocl_kernel("scopy", "scopy", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    aocl_arg_i(k, a++, (int)P(0));
    for (int i = 1; i < 6; i++) aocl_arg_i(k, a++, (int)d6[i]);
    for (int i = 0; i < 6; i++) aocl_arg_i(k, a++, (int)s[i]);
    int64_t outer = d6[0] * d6[1] * d6[2] * d6[3] * d6[4];
    aocl_arg_i(k, a++, (int)outer);
    size_t g[2] = {(size_t)d6[5], (size_t)outer};
    size_t l[2] = {d6[5] >= 64 ? 64 : (size_t)d6[5], d6[5] >= 64 ? 1 : (64 / (size_t)d6[5] > 0 ? 64 / (size_t)d6[5] : 1)};
    aocl_add(o, k, 2, g, l);
    o->impl = "scopy";
    o->bytes = 2.0 * (double)tb(G, op->out[0]);
    return 1;
}

static int prep_catn(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t n_in = P(0), outer = P(1), inner = P(2);
    if (n_in > AOCL_MAXK) return 0;
    int64_t ctot = 0;
    for (int i = 0; i < n_in; i++) ctot += P(3 + i);
    const size_t es = k3_esz(G->g.t[op->out[0]].dtype);
    char d[64];
    snprintf(d, sizeof d, "-DET=%s", etype(es));
    int64_t cpos = 0;
    for (int i = 0; i < n_in; i++) {
        const int64_t c = P(3 + i);
        cl_kernel k = aocl_kernel("scopy", "copy2d", d);
        aocl_arg_ptr(k, 0, G->g.t[op->in[i]].data);
        aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
        aocl_arg_i(k, 2, (int)(c * inner));
        aocl_arg_i(k, 3, (int)(c * inner));
        aocl_arg_i(k, 4, (int)(ctot * inner));
        aocl_arg_i(k, 5, (int)(cpos * inner));
        aocl_arg_i(k, 6, (int)outer);
        size_t g[2] = {(size_t)(c * inner), (size_t)outer};
        aocl_add(o, k, 2, g, NULL);
        cpos += c;
    }
    o->impl = "copy2d";
    o->bytes = 2.0 * (double)tb(G, op->out[0]);
    return 1;
}

/* ---- row ops ------------------------------------------------------------------------------------------------ */
static int row_lws(int64_t K) { return K >= 1024 ? 256 : K >= 256 ? 128 : K >= 64 ? 64 : 32; }

static int prep_softmax(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t M = P(0), K = P(1);
    char d[256];
    iodefs(G, op, d, sizeof d);
    int lw = row_lws(K);
    if (getenv("AOCL_SM2") && atoi(getenv("AOCL_SM2"))) {      /* vq-offload: sub-group rows (opt-in: exp * 1/sum) */
        cl_kernel k = aocl_kernel("softmax2", "softmax2", d);
        aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
        aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
        aocl_arg_i(k, 2, (int)K);
        size_t g = (size_t)M * 64, l = 64;
        aocl_add(o, k, 1, &g, &l);
        o->impl = "softmax2";
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
        return 1;
    }
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DLWS=%d", lw);
    cl_kernel k = aocl_kernel("softmax", "softmax", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 2, (int)K);
    size_t g = (size_t)M * lw, l = (size_t)lw;
    aocl_add(o, k, 1, &g, &l);
    o->impl = "softmax";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_lnorm(aocl_graph *G, k3_op *op, aocl_op *o, int rms)
{
    const int64_t M = P(0), K = P(1);
    char d[320];
    iodefs(G, op, d, sizeof d);
    int lw = row_lws(K);
    int hg = !rms && op->w[0] >= 0, hb = !rms && op->w[1] >= 0;
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DLWS=%d -DRMS=%d -DHAS_G=%d -DHAS_B=%d -DWT=%s -DBT=%s", lw, rms, hg, hb,
             hg && !wf16(op, 0) ? "float" : "half", hb && !wf16(op, 1) ? "float" : "half");
    cl_kernel k = aocl_kernel("lnorm", "lnorm", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, hg ? op->wp[0] : G->wsvm);
    aocl_arg_ptr(k, 2, hb ? op->wp[1] : G->wsvm);
    aocl_arg_ptr(k, 3, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 4, (int)K);
    aocl_arg_f(k, 5, (float)op->fp[0]);
    size_t g = (size_t)M * lw, l = (size_t)lw;
    aocl_add(o, k, 1, &g, &l);
    o->impl = rms ? "rmsnorm" : "lnorm";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_rope(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t R = P(0), H = P(1), hf = P(2);
    char d[256];
    iodefs(G, op, d, sizeof d);
    cl_kernel k = aocl_kernel("rope", "rope", d);
    for (int j = 0; j < 3; j++) aocl_arg_ptr(k, j, G->g.t[op->in[j]].data);
    aocl_arg_ptr(k, 3, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 4, (int)H);
    aocl_arg_i(k, 5, (int)hf);
    aocl_arg_i(k, 6, (int)R);
    size_t g[3] = {(size_t)hf, (size_t)H, (size_t)R};
    aocl_add(o, k, 3, g, NULL);
    o->impl = "rope";
    o->bytes = 2.0 * (double)tb(G, op->out[0]);
    return 1;
}

/* ---- GEMM family -------------------------------------------------------------------------------------------- */
static void gemm_launch(aocl_graph *G, aocl_op *o, k3_op *op, const void *A, const char *ta, const void *B, int wt16,
                        const float *bias, void *C, const char *tc, int M, int K, int N, int lda, int ldb, int ldc)
{
    char d[256];
    snprintf(d, sizeof d, "-DT0=%s -DU0=%s -DWT=%s", ta, tc, wt16 ? "half" : "float");
    cl_kernel k = aocl_kernel("gemm", "gemm", d);
    int a = 0;
    aocl_arg_ptr(k, a++, A);
    aocl_arg_ptr(k, a++, B);
    aocl_arg_ptr(k, a++, C);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_i(k, a++, M);
    aocl_arg_i(k, a++, K);
    aocl_arg_i(k, a++, N);
    aocl_arg_i(k, a++, lda);
    aocl_arg_i(k, a++, ldb);
    aocl_arg_i(k, a++, ldc);
    size_t g[2] = {(size_t)(N + 7) / 8, (size_t)(M + 3) / 4};
    size_t l[2] = {16, 4};
    if (g[0] < 16) { l[0] = g[0]; l[1] = 64 / l[0] < g[1] ? 64 / l[0] : g[1]; }
    if (l[1] > g[1]) l[1] = g[1];
    if (l[1] == 0) l[1] = 1;
    aocl_add(o, k, 2, g, l);
    o->impl = "gemm";
    o->flops += 2.0 * M * N * K;
    (void)G; (void)op;
}

static int prep_linear(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int M = (int)P(0), K = (int)P(1), N = (int)P(2);
    if (!isfloat(G, op->in[0]) || !isfloat(G, op->out[0])) return 0;
    const int Np = (int)rup(N, 8);
    float *bias = bias_pad(G, o, op, 1, N, Np);
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)N * K * (wf16(op, 0) ? 2 : 4);
    if (wf16(op, 0) && gemm8_launch(G, o, G->g.t[op->in[0]].data, tin(G, op, 0), (const uint16_t *)(G->wh + op->w[0]), K, 1,
                                    bias, G->g.t[op->out[0]].data, tout(G, op, 0), M, K, N, K, N))
        return 1;
    void *B = pack_kn(G, o, op, 0, N, K, Np, 0);
    gemm_launch(G, o, op, G->g.t[op->in[0]].data, tin(G, op, 0), B, wf16(op, 0), bias, G->g.t[op->out[0]].data, tout(G, op, 0),
                M, K, N, K, Np, N);
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)N * K * (wf16(op, 0) ? 2 : 4);
    return 1;
}


/* pass 2: batched matmul through the texture path: bpack (B of every batch -> an RGBA-float image of 8 halves per
 * texel) + bg8 (the gemm8 loop per batch). bmm2 reads both operands from buffers (8-16 loads per 128-256 FMA, buffer
 * loads cost ~3x a texel) and its NN form needs 544 B of registers (2 waves of 64): 38-57 GFLOP/s. Needs a binary16 B,
 * k-contiguous A and B0 * B1 * Kp <= 16384. AOCL_NOBMMI=1 keeps bmm2. */
static int bmmi_add(aocl_op *o, const void *A, const char *ta, const void *B, const char *tb_, void *C, const char *tc,
                    const int64_t *p)
{
    static int off = -1;
    if (off < 0) off = getenv("AOCL_NOBMMI") ? atoi(getenv("AOCL_NOBMMI")) : 0;
    const int64_t B0 = p[0], B1 = p[1], M = p[2], K = p[3], N = p[4], Kp = rup(K, 8), Np = rup(N, 8);
    /* small products stay on bmm2: two dispatches (pack + GEMM) cost more than they save (student attention, M = 16) */
    if (off || strcmp(tb_, "half") || p[9] != 1 || B0 * B1 * Kp > 16384 || Np / 8 > 16384 || M < 4 ||
        2.0 * B0 * B1 * M * N * K < 2e7) return 0;
    int slot = !o->img[0] ? 0 : !o->img[1] ? 1 : -1;
    if (slot < 0) return 0;
    cl_image_format fm = {CL_RGBA, CL_FLOAT};
    cl_image_desc ds;
    memset(&ds, 0, sizeof ds);
    ds.image_type = CL_MEM_OBJECT_IMAGE2D;
    ds.image_width = (size_t)Np / 8;
    ds.image_height = (size_t)(B0 * B1 * Kp);
    cl_int e;
    cl_mem img = clCreateImage(aocl_ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e);
    if (e != CL_SUCCESS) return 0;
    o->img[slot] = img;
    char d[300];
    snprintf(d, sizeof d, "-DT0=%s -DT1=%s -DU0=%s", ta, tb_, tc);
    cl_kernel kp = aocl_kernel("bmmi", "bpack", d);
    int a = 0;
    aocl_arg_ptr(kp, a++, B);
    aocl_arg_mem(kp, a++, img);
    int vp[9] = {(int)B1, (int)K, (int)N, (int)Kp, (int)p[10], (int)p[11], (int)p[12], (int)p[13], (int)p[14]};
    for (int i = 0; i < 9; i++) aocl_arg_i(kp, a++, vp[i]);
    size_t gp[3] = {(size_t)Np / 8, (size_t)Kp, (size_t)(B0 * B1)};
    aocl_add(o, kp, 3, gp, NULL);
    cl_kernel k = aocl_kernel("bmmi", "bg8", d);
    a = 0;
    aocl_arg_ptr(k, a++, A);
    aocl_arg_mem(k, a++, img);
    aocl_arg_ptr(k, a++, C);
    int vk[14] = {(int)B1, (int)M, (int)K, (int)N, (int)Kp, (int)p[5], (int)p[6], (int)p[7], (int)p[8],
                  (int)p[15], (int)p[16], (int)p[17], (int)p[18], (int)p[19]};
    for (int i = 0; i < 14; i++) aocl_arg_i(k, a++, vk[i]);
    size_t g[3] = {(size_t)Np / 8, (size_t)(M + 3) / 4, (size_t)(B0 * B1)}, l[3] = {8, 16, 1};
    wg8x16(g, l);
    aocl_add(o, k, 3, g, l);
    o->flops += 2.0 * B0 * B1 * M * N * K;
    return 1;
}

/* one bmm2 kernel on arbitrary tensors (p = the bmm_strided parameter block, p[9] == 1) */
static void bmm2_add(aocl_op *o, const void *A, const char *ta, const void *B, const char *tb_, void *C, const char *tc,
                     const int64_t *p, int nt)
{
    if (bmmi_add(o, A, ta, B, tb_, C, tc, p)) return;
    char d[300];
    snprintf(d, sizeof d, "-DT0=%s -DT1=%s -DU0=%s -DNT=%d", ta, tb_, tc, nt);
    cl_kernel k = aocl_kernel("bmm2", "bmm2", d);
    int a = 0;
    aocl_arg_ptr(k, a++, A);
    aocl_arg_ptr(k, a++, B);
    aocl_arg_ptr(k, a++, C);
    aocl_arg_i(k, a++, (int)p[1]);
    aocl_arg_i(k, a++, (int)p[2]);
    aocl_arg_i(k, a++, (int)p[3]);
    aocl_arg_i(k, a++, (int)p[4]);
    for (int i = 5; i < 20; i++) if (i != 9) aocl_arg_i(k, a++, (int)p[i]);
    size_t g[3] = {(size_t)(p[4] + (nt ? 3 : 7)) / (nt ? 4 : 8), (size_t)(p[2] + 3) / 4, (size_t)(p[0] * p[1])};
    size_t l[3] = {g[0] < 8 ? g[0] : 8, 1, 1};
    l[1] = 64 / l[0] < g[1] ? 64 / l[0] : g[1];
    aocl_add(o, k, 3, g, l);
    o->flops += 2.0 * p[0] * p[1] * p[2] * p[3] * p[4];
}

static int prep_bmm(aocl_graph *G, k3_op *op, aocl_op *o, const int64_t *p)
{
    const int64_t B0 = p[0], B1 = p[1], M = p[2], K = p[3], N = p[4];
    char d[256];
    iodefs(G, op, d, sizeof d);
    if (B0 * B1 * M * N < p[20]) {
        cl_kernel f = aocl_kernel("bmm", "fill0", d);
        aocl_arg_ptr(f, 0, G->g.t[op->out[0]].data);
        aocl_arg_i(f, 1, (int)p[20]);
        size_t g = (size_t)p[20];
        aocl_add(o, f, 1, &g, NULL);
    }
    static int nobmm2 = -1;
    if (nobmm2 < 0) nobmm2 = getenv("AOCL_NOBMM2") ? atoi(getenv("AOCL_NOBMM2")) : 0;
    if (bmmi_add(o, G->g.t[op->in[0]].data, tin(G, op, 0), G->g.t[op->in[1]].data, tin(G, op, 1), G->g.t[op->out[0]].data,
                 tout(G, op, 0), p)) {
        o->impl = "bmmi";
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
        return 1;
    }
    if (!nobmm2 && p[9] == 1 && ((p[13] == 1 && K % 8 == 0) || (p[14] == 1 && N >= 8))) {
        char d2[300];
        const int nt = p[13] == 1 && K % 8 == 0;
        snprintf(d2, sizeof d2, "%s -DNT=%d", d, nt);
        cl_kernel k = aocl_kernel("bmm2", "bmm2", d2);
        int a = 0;
        aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
        aocl_arg_ptr(k, a++, G->g.t[op->in[1]].data);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        aocl_arg_i(k, a++, (int)B1);
        aocl_arg_i(k, a++, (int)M);
        aocl_arg_i(k, a++, (int)K);
        aocl_arg_i(k, a++, (int)N);
        for (int i = 5; i < 20; i++) if (i != 9) aocl_arg_i(k, a++, (int)p[i]);
        size_t g[3] = {(size_t)(N + (nt ? 3 : 7)) / (nt ? 4 : 8), (size_t)(M + 3) / 4, (size_t)(B0 * B1)};
        size_t l[3] = {g[0] < 8 ? g[0] : 8, 1, 1};
        l[1] = 64 / l[0] < g[1] ? 64 / l[0] : g[1];
        aocl_add(o, k, 3, g, l);
        o->impl = p[13] == 1 && K % 8 == 0 ? "bmm2nt" : "bmm2nn";
        o->flops += 2.0 * B0 * B1 * M * N * K;
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
        return 1;
    }
    cl_kernel k = aocl_kernel("bmm", "bmm", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->in[1]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    aocl_arg_i(k, a++, (int)B1);
    aocl_arg_i(k, a++, (int)M);
    aocl_arg_i(k, a++, (int)K);
    aocl_arg_i(k, a++, (int)N);
    for (int i = 5; i < 20; i++) aocl_arg_i(k, a++, (int)p[i]);
    size_t g[3] = {(size_t)(N + 3) / 4, (size_t)(M + 3) / 4, (size_t)(B0 * B1)};
    aocl_add(o, k, 3, g, NULL);
    o->impl = "bmm";
    o->flops += 2.0 * B0 * B1 * M * N * K;
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
    return 1;
}

static int prep_matmul(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int M = (int)P(0), K = (int)P(1), N = (int)P(2);
    if (!isfloat(G, op->in[0]) || !isfloat(G, op->in[1]) || !isfloat(G, op->out[0])) return 0;
    k3_tensor *bt = &G->g.t[op->in[1]];
    if (bt->kind == TK_CONST && bt->dtype == DT_F16) {
        float *bias = bias_pad(G, o, op, -1, N, (int)rup(N, 8));
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)K * N * 2;
        if (gemm8_launch(G, o, G->g.t[op->in[0]].data, tin(G, op, 0), (const uint16_t *)(G->chost + bt->a), 1, N, bias,
                         G->g.t[op->out[0]].data, tout(G, op, 0), M, K, N, K, N))
            return 1;
    }
    if (bt->kind == TK_CONST) {                      /* constant B: packed like a linear weight ([K][N] source) */
        const int Np = (int)rup(N, 8), h = bt->dtype == DT_F16;
        const size_t es = h ? 2 : 4, bytes = (size_t)K * Np * es + 64;
        uint8_t *t = calloc(1, bytes);
        const uint8_t *src = G->chost + bt->a;
        for (int k = 0; k < K; k++) memcpy(t + (size_t)k * Np * es, src + (size_t)k * N * es, (size_t)N * es);
        void *B = aocl_svm(bytes);
        aocl_svm_write(B, t, bytes);
        free(t);
        o->own[0] = B;
        float *bias = bias_pad(G, o, op, -1, N, Np);
        gemm_launch(G, o, op, G->g.t[op->in[0]].data, tin(G, op, 0), B, h, bias, G->g.t[op->out[0]].data, tout(G, op, 0), M, K, N,
                    K, Np, N);
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)K * N * es;
        return 1;
    }
    if (N % 8 == 0) {
        float *bias = bias_pad(G, o, op, -1, N, N);
        gemm_launch(G, o, op, G->g.t[op->in[0]].data, tin(G, op, 0), bt->data, bt->dtype == DT_F16, bias, G->g.t[op->out[0]].data,
                    tout(G, op, 0), M, K, N, K, N, N);
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->in[1]) + tb(G, op->out[0]));
        return 1;
    }
    int64_t p[21] = {1, 1, M, K, N, 0, 0, 0, K, 1, 0, 0, 0, N, 1, 0, 0, 0, N, 1, (int64_t)M * N};
    return prep_bmm(G, op, o, p);
}

static int prep_conv(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int N = (int)P(0), IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OH = (int)P(5), OW = (int)P(6),
              KH = (int)P(7), KW = (int)P(8);
    if (!isfloat(G, op->in[0]) || !isfloat(G, op->out[0])) return 0;
    const int OCp = (int)rup(OC, 8), KK = IC * KH * KW;
    float *bias = bias_pad(G, o, op, 1, OC, OCp);
    o->flops = 2.0 * N * OC * OH * OW * (double)KK;
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)OC * KK * (wf16(op, 0) ? 2 : 4);
    static int convmode = -1;                       /* AOCL_CONV=i: im2col image + gemm8 (roles swapped), else convh */
    if (convmode < 0) convmode = getenv("AOCL_CONV") && getenv("AOCL_CONV")[0] == 'i';
    if (convmode && N == 1 && wf16(op, 0) && (OH * OW + 7) / 8 * ((rup(KK, 8) + 16383) / 16384) <= 16384) {
        const int Pn = OH * OW, Kp = (int)rup(KK, 8), P8 = (Pn + 7) / 8, nf = (Kp + 16383) / 16384;
        /* weights as the gemm8 A operand: [OC][Kp] half (rows zero-padded) */
        uint16_t *wa = calloc((size_t)OC * Kp + 8, 2);
        const uint16_t *w = (const uint16_t *)(G->wh + op->w[0]);
        for (int oc = 0; oc < OC; oc++) memcpy(wa + (size_t)oc * Kp, w + (size_t)oc * KK, (size_t)KK * 2);
        void *A = aocl_svm((size_t)OC * Kp * 2 + 64);
        aocl_svm_write(A, wa, (size_t)OC * Kp * 2);
        free(wa);
        o->own[3] = A;
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds;
        memset(&ds, 0, sizeof ds);
        ds.image_type = CL_MEM_OBJECT_IMAGE2D;
        ds.image_width = (size_t)P8 * nf;
        ds.image_height = nf > 1 ? 16384 : (size_t)Kp;
        cl_int e;
        cl_mem img = clCreateImage(aocl_ctx, CL_MEM_READ_WRITE, &fm, &ds, NULL, &e);
        if (e != CL_SUCCESS) { fprintf(stderr, "aocl: im2col image: %d\n", e); exit(4); }
        o->img[0] = img;
        char d[256];
        iodefs(G, op, d, sizeof d);
        if (nf > 1) snprintf(d + strlen(d), sizeof d - strlen(d), " -DNXW=%d", P8);
        cl_kernel ki = aocl_kernel("im2img", "im2img", d);
        int a = 0;
        aocl_arg_ptr(ki, a++, G->g.t[op->in[0]].data);
        aocl_arg_mem(ki, a++, img);
        int vi[15] = {IC, IH, IW, OW, KH, KW, (int)P(9), (int)P(10), (int)P(11), (int)P(12), (int)P(13), (int)P(14), Pn, KK, Kp};
        for (int i = 0; i < 15; i++) aocl_arg_i(ki, a++, vi[i]);
        size_t gi[2] = {(size_t)P8, (size_t)Kp}, li[2] = {64, 1};
        aocl_add(o, ki, 2, gi, li);
        /* gemm8: M = OC rows of weights, N = pixels, image B = im2col; bias per row: a row-bias epilogue */
        char d2[256];
        snprintf(d2, sizeof d2, "-DT0=half -DU0=%s -DROWBIAS=1%s", tout(G, op, 0), d + strlen(d) - (nf > 1 ? strlen(strstr(d, " -DNXW")) : 0));
        cl_kernel k = aocl_kernel("gemm8", "gemm8", d2);
        a = 0;
        aocl_arg_ptr(k, a++, A);
        aocl_arg_mem(k, a++, img);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        aocl_arg_ptr(k, a++, bias);
        aocl_arg_i(k, a++, OC);
        aocl_arg_i(k, a++, Kp);
        aocl_arg_i(k, a++, Pn);
        aocl_arg_i(k, a++, Kp);
        aocl_arg_i(k, a++, Pn);
        size_t g[2] = {(size_t)P8, (size_t)(OC + 3) / 4}, l[2] = {8, 16};
        wg8x16(g, l);
        aocl_add(o, k, 2, g, l);
        o->impl = "convi";
        return 1;
    }
    static int noconvh = -1;
    if (noconvh < 0) noconvh = getenv("AOCL_NOCONVH") ? atoi(getenv("AOCL_NOCONVH")) : 0;
    if (!noconvh && N == 1 && IC >= 3 && wf16(op, 0) && OCp / 8 * ((rup(IC, 8) * KH * KW + 16383) / 16384) <= 16384) {
        const int ICp = (int)rup(IC, 8), KKp = ICp * KH * KW;
        /* weights (oc, k = (kh * KW + kw) * IC + ic) <- w[oc][ic][kh][kw] */
        const uint16_t *w = (const uint16_t *)(G->wh + op->w[0]);
        uint16_t *t = calloc((size_t)KKp * OCp, 2);
        for (int oc = 0; oc < OC; oc++)
            for (int ic = 0; ic < IC; ic++)
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++)
                        t[(size_t)((kh * KW + kw) * ICp + ic) * OCp + oc] = w[((size_t)(oc * IC + ic) * KH + kh) * KW + kw];
        cl_mem img = img8(o, t, OCp, KKp);
        free(t);
        const int PHh = (int)P(11), PWw = (int)P(12);
        void *xh = aocl_svm((size_t)ICp * (IH + 2 * PHh) * (IW + 2 * PWw) * 2 + 64);
        o->own[3] = xh;
        char d[256];
        iodefs(G, op, d, sizeof d);
        if (KKp > 16384) snprintf(d + strlen(d), sizeof d - strlen(d), " -DNXW=%d", OCp / 8);
        cl_kernel kt = aocl_kernel("convh", "nchw2nhwc", d);
        aocl_arg_ptr(kt, 0, G->g.t[op->in[0]].data);
        aocl_arg_ptr(kt, 1, xh);
        aocl_arg_i(kt, 2, IC);
        aocl_arg_i(kt, 3, IH);
        aocl_arg_i(kt, 4, IW);
        aocl_arg_i(kt, 5, PHh);
        aocl_arg_i(kt, 6, PWw);
        aocl_arg_i(kt, 7, ICp);
        size_t gt[2] = {(size_t)IH * IW, (size_t)ICp / 8}, lt[2] = {64, 1};
        aocl_add(o, kt, 2, gt, lt);
        /* pass 2: im2col8 into a shared scratch + convg (gemm8's 512-B loop; convh's 544-592 B cost one of three
         * resident waves: 70-83 vs 134-139 GFLOP/s). AOCL_CONV=h keeps convh; AOCL_I2C_MB sizes the scratch (one
         * buffer shared by all convs: the queue is in order). */
        static void *i2c = NULL;
        static size_t i2c_cap = 0;
        static int cmode = -1;
        if (cmode < 0) cmode = getenv("AOCL_CONV") && getenv("AOCL_CONV")[0] == 'h';
        if (!i2c_cap) i2c_cap = (size_t)(getenv("AOCL_I2C_MB") ? atoi(getenv("AOCL_I2C_MB")) : 96) << 20;
        const size_t Pn = (size_t)OH * OW, colb = Pn * KKp * 2;
        if (!cmode && colb <= i2c_cap) {
            if (!i2c) i2c = aocl_svm(i2c_cap + 64);
            cl_kernel ki = aocl_kernel("convg", "im2col8", d);
            int a = 0;
            aocl_arg_ptr(ki, a++, xh);
            aocl_arg_ptr(ki, a++, i2c);
            int vi[11] = {ICp, IW, OW, KW, (int)P(9), (int)P(10), PWw, (int)P(13), (int)P(14), (int)Pn, KKp};
            for (int i = 0; i < 11; i++) aocl_arg_i(ki, a++, vi[i]);
            size_t gi[2] = {(size_t)KKp / 8, Pn}, li[2] = {KKp / 8 < 64 ? (size_t)KKp / 8 : 64, 1};
            aocl_add(o, ki, 2, gi, li);
            cl_kernel k = aocl_kernel("convg", "convg", d);
            a = 0;
            aocl_arg_ptr(k, a++, i2c);
            aocl_arg_mem(k, a++, img);
            aocl_arg_ptr(k, a++, bias);
            aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
            aocl_arg_i(k, a++, (int)Pn);
            aocl_arg_i(k, a++, KKp);
            aocl_arg_i(k, a++, OC);
            size_t g[2] = {(size_t)OCp / 8, (Pn + 3) / 4}, l[2] = {8, 16};
            wg8x16(g, l);
            aocl_add(o, k, 2, g, l);
            o->impl = "convg";
            return 1;
        }
        cl_kernel k = aocl_kernel("convh", "convh", d);
        int a = 0;
        aocl_arg_ptr(k, a++, xh);
        aocl_arg_mem(k, a++, img);
        aocl_arg_ptr(k, a++, bias);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        int v[14] = {ICp, IH, IW, OC, OH, OW, KH, KW, (int)P(9), (int)P(10), (int)P(11), (int)P(12), (int)P(13), (int)P(14)};
        for (int i = 0; i < 14; i++) aocl_arg_i(k, a++, v[i]);
        size_t g[2] = {(size_t)OCp / 8, (size_t)(OH * OW + 3) / 4}, l[2] = {8, 16};
        wg8x16(g, l);
        aocl_add(o, k, 2, g, l);
        o->impl = "convh";
        return 1;
    }
    void *wt = pack_kn(G, o, op, 0, OC, KK, OCp, 0);
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DWT=%s", wf16(op, 0) ? "half" : "float");
    cl_kernel k = aocl_kernel("conv", "conv", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, wt);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    int v[15] = {IC, IH, IW, OC, OH, OW, KH, KW, (int)P(9), (int)P(10), (int)P(11), (int)P(12), (int)P(13), (int)P(14), OCp};
    for (int i = 0; i < 15; i++) aocl_arg_i(k, a++, v[i]);
    size_t g[3] = {(size_t)(OW + 3) / 4, (size_t)OH, (size_t)N * (OCp / 8)};
    size_t l[3] = {g[0] < 16 ? g[0] : 16, 1, 1};
    l[1] = 64 / l[0] < g[1] ? 64 / l[0] : g[1];
    aocl_add(o, k, 3, g, l);
    o->impl = "conv";
    o->flops = 2.0 * N * OC * OH * OW * (double)KK;
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0])) + (double)OC * KK * (wf16(op, 0) ? 2 : 4);
    return 1;
}

static int prep_convt(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int N = (int)P(0), IC = (int)P(1), OC = (int)P(4), OH = (int)P(5), OW = (int)P(6), KH = (int)P(7), KW = (int)P(8),
              Gp = (int)P(15);
    if (!isfloat(G, op->in[0]) || !isfloat(G, op->out[0]) || Gp <= 0) return 0;
    float *bias = bias_pad(G, o, op, 1, OC, (int)rup(OC, 8));
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DWT=%s", wf16(op, 0) ? "half" : "float");
    if (N == 1 && Gp == 1 && KH == 4 && KW == 4 && P(9) == 4 && P(10) == 4 && !P(11) && !P(12) && P(13) == 1 && P(14) == 1 &&
        OH == 4 * P(2) && OW == 4 * P(3) && !getenv("AOCL_NOCONVTS4")) {
        cl_kernel k = aocl_kernel("convts4", "convts4", d);       /* vq-offload: 4 x 4 block per input pixel */
        int a = 0;
        aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
        aocl_arg_ptr(k, a++, op->wp[0]);
        aocl_arg_ptr(k, a++, bias);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        int v[4] = {IC, (int)P(2), (int)P(3), OC};
        for (int i = 0; i < 4; i++) aocl_arg_i(k, a++, v[i]);
        const size_t HW = (size_t)P(2) * P(3);
        size_t g[2] = {(HW + 63) / 64 * 64, (size_t)OC}, l[2] = {64, 1};
        aocl_add(o, k, 2, g, l);
        o->impl = "convts4";
        o->flops = 2.0 * OC * OH * OW * (double)IC;
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
        return 1;
    }
    if (N == 1 && Gp == 1 && P(9) == KH && P(10) == KW && !P(11) && !P(12) && P(13) == 1 && P(14) == 1) {
        cl_kernel k = aocl_kernel("convts", "convts", d);
        int a = 0;
        aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
        aocl_arg_ptr(k, a++, op->wp[0]);
        aocl_arg_ptr(k, a++, bias);
        aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
        int v[8] = {IC, (int)P(2), (int)P(3), OC, OH, OW, KH, KW};
        for (int i = 0; i < 8; i++) aocl_arg_i(k, a++, v[i]);
        size_t g[3] = {(size_t)OW, (size_t)OH, (size_t)(OC + 3) / 4}, l[3] = {OW >= 64 ? 64 : (size_t)OW, 1, 1};
        aocl_add(o, k, 3, g, l);
        o->impl = "convts";
        o->flops = 2.0 * OC * OH * OW * (double)IC;
        o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
        return 1;
    }
    cl_kernel k = aocl_kernel("convt", "convt", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, op->wp[0]);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    for (int i = 1; i <= 15; i++) aocl_arg_i(k, a++, (int)P(i));
    aocl_arg_i(k, a++, N);
    size_t g[3] = {(size_t)OW, (size_t)OH, (size_t)N * OC};
    aocl_add(o, k, 3, g, NULL);
    o->impl = "convt";
    o->flops = 2.0 * N * OC * OH * OW * (double)(IC / Gp) * KH * KW / ((double)P(9) * P(10));
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

/* vq-ports: grouped conv2d (depthwise x m and general groups), N = 1, gather form */
static int prep_gconv(aocl_graph *G, k3_op *op, aocl_op *o)
{
    if (P(0) != 1 || !isfloat(G, op->in[0]) || !isfloat(G, op->out[0]) || P(15) <= 0) return 0;
    const int OC = (int)P(4), OH = (int)P(5), OW = (int)P(6);
    float *bias = bias_pad(G, o, op, 1, OC, (int)rup(OC, 8));
    char d[256];
    iodefs(G, op, d, sizeof d);
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DWT=%s", wf16(op, 0) ? "half" : "float");
    cl_kernel k = aocl_kernel("gconv", "gconv", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, op->wp[0]);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    for (int i = 1; i <= 15; i++) aocl_arg_i(k, a++, (int)P(i));
    aocl_arg_i(k, a++, op->w[1] >= 0);
    size_t g[3] = {(size_t)OW, (size_t)OH, (size_t)OC};
    aocl_add(o, k, 3, g, NULL);
    o->impl = "gconv";
    o->flops = 2.0 * OC * OH * OW * (double)(P(1) / P(15)) * P(7) * P(8);
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_maxpool(aocl_graph *G, k3_op *op, aocl_op *o)
{
    char d[256];
    iodefs(G, op, d, sizeof d);
    cl_kernel k = aocl_kernel("maxpool", "maxpool", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 2, (int)(P(0) * P(1)));
    for (int i = 2; i <= 13; i++) aocl_arg_i(k, i + 1, (int)P(i));
    aocl_arg_i(k, 15, P(14) == 1);
    size_t g[3] = {(size_t)P(5), (size_t)P(4), (size_t)(P(0) * P(1))};
    aocl_add(o, k, 3, g, NULL);
    o->impl = "maxpool";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_im2col(aocl_graph *G, k3_op *op, aocl_op *o)
{
    char d[256];
    iodefs(G, op, d, sizeof d);
    cl_kernel k = aocl_kernel("im2col", "im2col", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
    const int idx[12] = {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 12; i++) aocl_arg_i(k, 2 + i, (int)P(idx[i]));
    aocl_arg_i(k, 14, P(13) == 1);
    const int64_t rows = P(3) * P(4), KK = P(0) * P(5) * P(6);
    aocl_arg_i(k, 15, (int)rows);
    size_t g[2] = {(size_t)KK, (size_t)rows};
    aocl_add(o, k, 2, g, NULL);
    o->impl = "im2col";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_sdpa(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t BH = P(0), S = P(1), D = P(2), T = P(3) ? P(3) : P(1);     /* T: Skv (vq-ports) */
    static int naive = -1;
    if (naive < 0) naive = getenv("AOCL_SDPA_NAIVE") ? atoi(getenv("AOCL_SDPA_NAIVE")) : 0;
    char d[320];
    iodefs(G, op, d, sizeof d);
    if (!naive && D % 8 == 0 && D >= 8) {
        /* q k^T (fp32 scores) -> softmax(scale *) in place (fp32 P) -> P v: the reference's arithmetic in three kernels */
        float *sc = aocl_svm((size_t)BH * S * T * 4 + 64);
        o->own[0] = sc;
        const int64_t pqk[21] = {BH, 1, S, D, T, 0, S * D, 0, D, 1, 0, T * D, 0, 1, D, 0, S * T, 0, T, 1, BH * S * T};
        bmm2_add(o, G->g.t[op->in[0]].data, tin(G, op, 0), G->g.t[op->in[1]].data, tin(G, op, 1), sc, "float", pqk, 1);
        int lw = row_lws(T);
        char ds[160];
        snprintf(ds, sizeof ds, "-DT0=float -DU0=float -DLWS=%d -DSCALED=1", lw);
        cl_kernel k = aocl_kernel("softmax", "softmax", ds);
        aocl_arg_ptr(k, 0, sc);
        aocl_arg_ptr(k, 1, sc);
        aocl_arg_i(k, 2, (int)T);
        aocl_arg_f(k, 3, 1.0f / sqrtf((float)D));
        size_t g = (size_t)(BH * S) * lw, l = (size_t)lw;
        aocl_add(o, k, 1, &g, &l);
        const int64_t ppv[21] = {BH, 1, S, T, D, 0, S * T, 0, T, 1, 0, T * D, 0, D, 1, 0, S * D, 0, D, 1, BH * S * D};
        bmm2_add(o, sc, "float", G->g.t[op->in[2]].data, tin(G, op, 2), G->g.t[op->out[0]].data, tout(G, op, 0), ppv, 0);
        o->impl = "sdpa3";
        o->bytes = 4.0 * (double)tb(G, op->out[0]);
        return 1;
    }
    if (S > 6144 || T != S) return 0;
    snprintf(d + strlen(d), sizeof d - strlen(d), "-DLWS=64 -DSMAX=%d", (int)rup(S, 64));
    cl_kernel k = aocl_kernel("sdpa", "sdpa", d);
    for (int j = 0; j < 3; j++) aocl_arg_ptr(k, j, G->g.t[op->in[j]].data);
    aocl_arg_ptr(k, 3, G->g.t[op->out[0]].data);
    aocl_arg_i(k, 4, (int)S);
    aocl_arg_i(k, 5, (int)D);
    aocl_arg_f(k, 6, 1.0f / sqrtf((float)D));
    size_t g[2] = {(size_t)S * 64, (size_t)BH}, l[2] = {64, 1};
    aocl_add(o, k, 2, g, l);
    o->impl = "sdpa";
    o->flops = 4.0 * BH * S * S * D;
    o->bytes = 4.0 * (double)tb(G, op->out[0]);
    return 1;
}

/* ---- int8 ------------------------------------------------------------------------------------------------- */
static int prep_quant(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int64_t M = P(0), K = P(1);
    if (!isfloat(G, op->in[0]) || G->g.t[op->in[1]].dtype != DT_F32) return 0;
    char d[256];
    int lw = row_lws(K);
    snprintf(d, sizeof d, "-DT0=%s -DLWS=%d", tin(G, op, 0), lw);
    cl_kernel k = aocl_kernel("quant", "quant", d);
    aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, 1, G->g.t[op->in[1]].data);
    aocl_arg_ptr(k, 2, G->g.t[op->out[0]].data);
    aocl_arg_ptr(k, 3, G->g.t[op->out[1]].data);
    aocl_arg_i(k, 4, (int)K);
    size_t g = (size_t)M * lw, l = (size_t)lw;
    aocl_add(o, k, 1, &g, &l);
    o->impl = "quant";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

static int prep_lins8(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int M = (int)P(0), K = (int)P(1);
    const int three = op->kind == K_LINEAR3_DQ_S8, add = op->kind == K_LINEAR_DQ_ADD_S8;
    const int N0 = three ? (int)P(2) : (int)P(2), N1 = three ? (int)P(3) : 0, N2 = three ? (int)P(4) : 0;
    const int N = three ? N0 + N1 + N2 : N0;
    if (wf16(op, 2)) return 0;
    const int Np = (int)rup(N, 8), K4 = K / 4;
    uint32_t *q = calloc((size_t)(K4 > 0 ? K4 : 1) * Np, 4);
    const int8_t *w = (const int8_t *)(G->wh + op->w[0]);
    for (int kw = 0; kw < K4; kw++)
        for (int n = 0; n < Np; n++) {
            uint32_t v = 0;
            for (int j = 0; j < 4; j++) v |= (uint32_t)(uint8_t)((n < N ? w[(size_t)n * K + kw * 4 + j] : 0) + 128) << (8 * j);
            q[(size_t)kw * Np + n] = v;
        }
    cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc ds;
    memset(&ds, 0, sizeof ds);
    ds.image_type = CL_MEM_OBJECT_IMAGE2D;
    ds.image_width = (size_t)Np / 4;
    ds.image_height = (size_t)(K4 > 0 ? K4 : 1);
    cl_int ie;
    cl_mem Bq = clCreateImage(aocl_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, q, &ie);
    if (ie != CL_SUCCESS || K4 > 16384) { free(q); return 0; }
    free(q);
    o->img[0] = Bq;
    float *bias = bias_pad(G, o, op, 1, N, Np);
    char d[384];
    snprintf(d, sizeof d, "-DT2=%s -DU0=%s -DU1=%s -DU2=%s -DNOUT3=%d -DADD=%d -DHAS_BIAS=%d", add ? tin(G, op, 2) : "float",
             tout(G, op, 0), three ? tout(G, op, 1) : "float", three && op->nout > 2 ? tout(G, op, 2) : "float", three, add,
             op->w[1] >= 0);
    static int inl = -1;
    if (inl < 0) inl = getenv("AOCL_S8_INLINE_EPI") ? atoi(getenv("AOCL_S8_INLINE_EPI")) : 0;
    int *accbuf = NULL;
    if (!inl) {
        accbuf = aocl_svm((size_t)M * Np * 4 + 64);
        o->own[1] = accbuf;
        strncat(d, " -DACCOUT=1", sizeof d - strlen(d) - 1);
    }
    cl_kernel k = aocl_kernel("lins8", "lins8", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->in[1]].data);
    aocl_arg_mem(k, a++, Bq);
    aocl_arg_ptr(k, a++, op->wp[0]);
    aocl_arg_ptr(k, a++, bias);
    aocl_arg_ptr(k, a++, op->wp[2]);
    aocl_arg_ptr(k, a++, add ? G->g.t[op->in[2]].data : bias);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    aocl_arg_ptr(k, a++, three ? G->g.t[op->out[1]].data : G->g.t[op->out[0]].data);
    aocl_arg_ptr(k, a++, three && op->nout > 2 ? G->g.t[op->out[2]].data : G->g.t[op->out[0]].data);
    aocl_arg_i(k, a++, M);
    aocl_arg_i(k, a++, K);
    aocl_arg_i(k, a++, N);
    aocl_arg_i(k, a++, Np);
    aocl_arg_i(k, a++, N0);
    aocl_arg_i(k, a++, N1);
    if (accbuf) aocl_arg_ptr(k, a++, accbuf);
    size_t g[2] = {(size_t)(N + 7) / 8, (size_t)(M + 3) / 4};
    size_t l[2] = {16, 4};
    if (g[0] < 16) { l[0] = g[0]; l[1] = 64 / l[0]; }
    if (l[1] > g[1]) l[1] = g[1];
    if (!l[1]) l[1] = 1;
    aocl_add(o, k, 2, g, l);
    if (accbuf) {
        cl_kernel e = aocl_kernel("lins8", "dqepi", d);
        int b = 0;
        aocl_arg_ptr(e, b++, accbuf);
        aocl_arg_ptr(e, b++, G->g.t[op->in[1]].data);
        aocl_arg_ptr(e, b++, bias);
        aocl_arg_ptr(e, b++, op->wp[2]);
        aocl_arg_ptr(e, b++, add ? G->g.t[op->in[2]].data : bias);
        aocl_arg_ptr(e, b++, G->g.t[op->out[0]].data);
        aocl_arg_ptr(e, b++, three ? G->g.t[op->out[1]].data : G->g.t[op->out[0]].data);
        aocl_arg_ptr(e, b++, three && op->nout > 2 ? G->g.t[op->out[2]].data : G->g.t[op->out[0]].data);
        aocl_arg_i(e, b++, M);
        aocl_arg_i(e, b++, N);
        aocl_arg_i(e, b++, Np);
        aocl_arg_i(e, b++, N0);
        aocl_arg_i(e, b++, N1);
        size_t ge[2] = {(size_t)N, (size_t)M}, le[2] = {64, 1};
        aocl_add(o, e, 2, ge, le);
    }
    o->impl = "lins8";
    o->flops = 2.0 * M * N * K;
    o->bytes = (double)tb(G, op->in[0]) + (double)N * K + (double)M * N * 2;
    return 1;
}

/* upsample_nearest on the GPU (pass 3; was the CPU reference: 2 YOLOv8n ops, the GPU idled behind each) */
static int prep_ups(aocl_graph *G, k3_op *op, aocl_op *o)
{
    const int NC = (int)P(0), IH = (int)P(1), IW = (int)P(2), OH = (int)P(3), OW = (int)P(4);
    char d[64];
    snprintf(d, sizeof d, "-DET=%s", etype(k3_esz(G->g.t[op->in[0]].dtype)));
    cl_kernel k = aocl_kernel("ups", "ups", d);
    int a = 0;
    aocl_arg_ptr(k, a++, G->g.t[op->in[0]].data);
    aocl_arg_ptr(k, a++, G->g.t[op->out[0]].data);
    aocl_arg_i(k, a++, IH);
    aocl_arg_i(k, a++, IW);
    aocl_arg_i(k, a++, OH);
    aocl_arg_i(k, a++, OW);
    size_t g[3] = {(size_t)OW, (size_t)OH, (size_t)NC}, l[3] = {OW >= 64 ? 64 : (size_t)OW, 1, 1};
    aocl_add(o, k, 3, g, l);
    o->impl = "ups";
    o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
    return 1;
}

int aocl_kern_prepare(aocl_graph *G, int idx)
{
    k3_op *op = &G->g.ops[idx];
    aocl_op *o = &G->ao[idx];
    switch (op->kind) {
    case K_ADD: return prep_ew2(G, op, o, 0, P(0));
    case K_MUL: return prep_ew2(G, op, o, 2, P(0));
    case K_SILU_MUL: return prep_ew2(G, op, o, 40, P(0));
    case K_RELU: return prep_ew1(G, op, o, 8, P(0), 0, 0);
    case K_SIGMOID: return prep_ew1(G, op, o, 7, P(0), 0, 0);
    case K_GELU: return prep_ew1(G, op, o, 12, P(0), 0, 0);
    case K_GELU_EXACT: return prep_ew1(G, op, o, 13, P(0), 0, 0);
    case K_SILU: return prep_ew1(G, op, o, 14, P(0), 0, 0);
    case K_TANH: return prep_ew1(G, op, o, 6, P(0), 0, 0);
    case K_SOFTPLUS: return prep_ew1(G, op, o, 50, P(0), 0, 0);
    case K_MUL_SCALAR: return prep_ew1(G, op, o, 100, P(0), (float)op->fp[0], 0);
    case K_EWISE1: {
        const int opc = (int)P(0);
        if (opc < 0 || opc > 30 || opc == 18 || (opc > 20 && opc < 30)) return 0;
        return prep_ew1(G, op, o, opc, P(1), (float)op->fp[0], (float)op->fp[1]);
    }
    case K_EWISE_SCALAR: {
        const int opc = (int)P(0);
        if (opc < 0 || opc > 9 || opc == 7) return 0;
        return prep_ew1(G, op, o, 200 + opc, P(1), (float)op->fp[0], 0);
    }
    case K_EWISE2: return prep_ewise2(G, op, o);
    case K_CAST:
        if (!isfloat(G, op->in[0]) || !isfloat(G, op->out[0])) return 0;
        {
            char d[256];
            iodefs(G, op, d, sizeof d);
            cl_kernel k = aocl_kernel("cast", "cast", d);
            aocl_arg_ptr(k, 0, G->g.t[op->in[0]].data);
            aocl_arg_ptr(k, 1, G->g.t[op->out[0]].data);
            aocl_arg_i(k, 2, (int)P(0));
            size_t g = (size_t)(P(0) + 3) / 4;
            aocl_add(o, k, 1, &g, NULL);
            o->impl = "cast";
            o->bytes = (double)(tb(G, op->in[0]) + tb(G, op->out[0]));
            return 1;
        }
    case K_STRIDED_COPY: return prep_scopy(G, op, o);
    case K_CATN: return prep_catn(G, op, o);
    case K_SOFTMAX: return prep_softmax(G, op, o);
    case K_LAYER_NORM: return prep_lnorm(G, op, o, 0);
    case K_RMS_NORM: return prep_lnorm(G, op, o, 1);
    case K_ROPE_HALF: return prep_rope(G, op, o);
    case K_LINEAR: return prep_linear(G, op, o);
    case K_MATMUL: return prep_matmul(G, op, o);
    case K_BMM_STRIDED:
        for (int j = 0; j < 2; j++) if (!isfloat(G, op->in[j])) return 0;
        return prep_bmm(G, op, o, op->ip);
    case K_CONV2D: return prep_conv(G, op, o);
    case K_CONV_T2D: return prep_convt(G, op, o);
    case K_MAXPOOL2D: return prep_maxpool(G, op, o);
    case K_CONV2D_GROUPED: return prep_gconv(G, op, o);
    case K_UPSAMPLE_NEAREST: return getenv("AOCL_CPU_UPS") ? 0 : prep_ups(G, op, o);
    case K_IM2COL: return prep_im2col(G, op, o);
    case K_SDPA: return prep_sdpa(G, op, o);
    case K_QUANTIZE_ROWS_S8: return prep_quant(G, op, o);
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: return prep_lins8(G, op, o);
    default: return 0;
    }
}
