/* aocl_cnn.c: fused CNN path of the aocl backend (pass 3, AOCL_CNN=1; kernels.cl section "cnn").
 *
 * For a plan made only of CNN ops (conv2d, silu, add, catn, maxpool2d, upsample_nearest, a cast from the fp32 graph
 * input and casts to the fp32 graph outputs; YOLOv8n is one) the whole graph is re-planned at prepare time:
 *   - activations move from the plan's NCHW SVM tensors into "arenas" (one buffer per activation width, 8-channel
 *     blocks as 16-byte texels: kernels.cl "cnn"), read through an image2d view (texture path) or the buffer;
 *   - conv2d becomes one direct-convolution kernel (no NHWC copy, no im2col) with the bias, the SiLU that follows it
 *     and a residual add that follows that fused into its epilogue (the silu / add ops become no-ops);
 *   - catn is zero-copy: its inputs (and the tensors chunk views alias) are placed at their channel offsets in the
 *     concat's storage, so their producers write there directly; a copy kernel only where two placements conflict;
 *   - the input cast imports NCHW fp32 into the arena, the output casts export the arena to NCHW fp32.
 * Any other op kind, or a shape the kernels do not cover, leaves the graph to the per-op path (aocl_kern.c).
 * Numerics: fp16 storage as the per-op path, but one rounding per fused op chain (conv + bias + SiLU [+ residual])
 * instead of one per op; AOCL_CNN_HM selects fp32 (0, default), half (1) or chunked half (2) products and sums. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aocl.h"

#define P(i) (op->ip[i])
#define CNN_MAXAR 64

typedef struct { cl_mem buf, img; int W, Wp, rows; } carena;
typedef struct { int ar, row; } chome;

static size_t rupz(size_t a, size_t b) { return (a + b - 1) / b * b; }
static int envi(const char *n, int d) { const char *s = getenv(n); return s ? atoi(s) : d; }

typedef struct {
    aocl_graph *G;
    int nt, rdimg, pitch_px;
    size_t maxh;
    int *C, *H, *W, *isact, *base, *coff, *prod, *ncons, *cons1, *aliased, *isout, *mat;
    chome *home;
    carena ar[CNN_MAXAR];
    int nar;
} cnn_t;

static int fail(const char *why, int a)
{
    if (aocl_verbose || getenv("AOCL_CNN_VERBOSE")) printf("AOCL_CNN off: %s (%d)\n", why, a);
    return 0;
}

/* base tensor of an alias chain and the element offset into it */
static int rbase(k3_graph *g, int t, int64_t *off)
{
    int64_t o = 0;
    while (g->t[t].kind == TK_ALIAS) { o += g->t[t].b; t = (int)g->t[t].a; }
    if (off) *off = o;
    return t;
}

static int setshape(cnn_t *c, int t, int C, int H, int W, int *chg)
{
    if (C <= 0 || H <= 0 || W <= 0) return 1;
    if (!c->H[t]) { c->C[t] = C; c->H[t] = H; c->W[t] = W; (*chg)++; return 1; }
    return c->C[t] == C && c->H[t] == H && c->W[t] == W;
}
static int sethw(cnn_t *c, int t, int H, int W, int *chg)
{
    k3_graph *g = &c->G->g;
    if (!H || c->H[t]) return !c->H[t] || (c->H[t] == H && c->W[t] == W);
    if (g->t[t].nelem % ((int64_t)H * W)) return 0;
    return setshape(c, t, (int)(g->t[t].nelem / ((int64_t)H * W)), H, W, chg);
}
static int copyshape(cnn_t *c, int a, int b, int *chg)
{
    if (c->H[a] && !c->H[b]) return setshape(c, b, c->C[a], c->H[a], c->W[a], chg);
    if (c->H[b] && !c->H[a]) return setshape(c, a, c->C[b], c->H[b], c->W[b], chg);
    return !c->H[a] || (c->C[a] == c->C[b] && c->H[a] == c->H[b] && c->W[a] == c->W[b]);
}

static int is_import(k3_graph *g, k3_op *op) { return op->kind == K_CAST && g->t[op->in[0]].dtype == DT_F32 && g->t[op->out[0]].dtype == DT_F16; }
static int is_export(k3_graph *g, k3_op *op) { return op->kind == K_CAST && g->t[op->in[0]].dtype == DT_F16 && g->t[op->out[0]].dtype == DT_F32; }

/* activation storage of tensor t: arena + first row (aliases: the base's rows + the channel offset's blocks) */
static chome hof(cnn_t *c, int t)
{
    int64_t off;
    int b = rbase(&c->G->g, t, &off);
    chome h = c->home[b];
    if (h.ar >= 0) h.row += (int)(off / ((int64_t)c->H[b] * c->W[b]) / 8) * c->H[b];
    return h;
}
static int cb8(int C) { return (C + 7) / 8; }

static int newgroup(cnn_t *c, int b)
{
    const int rows = cb8(c->C[b]) * c->H[b], W = c->W[b];
    int a;
    for (a = 0; a < c->nar; a++)
        if (c->ar[a].W == W && c->ar[a].rows + rows <= (int)c->maxh) break;
    if (a == c->nar) {
        if (c->nar == CNN_MAXAR || rows > (int)c->maxh) return 0;
        c->ar[a].W = W;
        c->ar[a].rows = 0;
        c->nar++;
    }
    c->home[b].ar = a;
    c->home[b].row = c->ar[a].rows;
    c->ar[a].rows += rows;
    return 1;
}

/* kernel argument for reading an arena: its image view or the buffer */
static cl_mem rd(cnn_t *c, int a) { return c->rdimg ? c->ar[a].img : c->ar[a].buf; }

/* 2-D launch with work-groups of up to LW fibres: x extent min(LW, g0), the rest of the group along y (so that maps
 * with few pixel tiles still fill whole waves) */
static void add2(aocl_op *o, cl_kernel k, size_t g0, size_t g1, size_t LW)
{
    size_t l0 = LW < g0 ? LW : g0, l1 = LW / l0;
    if (l1 > g1) l1 = g1;
    if (l1 < 1) l1 = 1;
    size_t g[2] = {g0, g1}, l[2] = {l0, l1};
    aocl_add(o, k, 2, g, l);
}

static int prep_cconv(cnn_t *c, int i, int out, int res, int act)
{
    aocl_graph *G = c->G;
    k3_op *op = &G->g.ops[i];
    aocl_op *o = &G->ao[i];
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OH = (int)P(5), OW = (int)P(6), KH = (int)P(7),
              KW = (int)P(8), ICB = cb8(IC), OCB = cb8(OC), KR = KH * KW * ICB * 8;
    if (KR > 16384 || OCB > 16384) return 0;
    /* AOCL_CNN_LOOPIC=1 (cconv only): input-channel blocks outer, taps inner, weights icb-major */
    const int loopic = envi("AOCL_CNN_LOOPIC", 0) && !envi("AOCL_CNN_WLOC", 0) && !envi("AOCL_CNN_K2", 0);
    /* weights: texel (ocb, ((kh * KW + kw) * ICB + icb) * 8 + j) = w[ocb * 8 .. + 7][icb * 8 + j][kh][kw]
     * (loopic: texel (ocb, ((icb * KH + kh) * KW + kw) * 8 + j)) */
    const uint16_t *w = (const uint16_t *)(G->wh + op->w[0]);
    uint16_t *t = calloc((size_t)KR * OCB * 8, 2);
    for (int oc = 0; oc < OC; oc++)
        for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const size_t k = loopic ? (size_t)(((ic / 8) * KH + kh) * KW + kw) * 8 + ic % 8
                                            : (size_t)((kh * KW + kw) * ICB + ic / 8) * 8 + ic % 8;
                    t[(k * OCB + oc / 8) * 8 + oc % 8] = w[((size_t)(oc * IC + ic) * KH + kh) * KW + kw];
                }
    cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc ds;
    memset(&ds, 0, sizeof ds);
    ds.image_type = CL_MEM_OBJECT_IMAGE2D;
    ds.image_width = (size_t)OCB;
    ds.image_height = (size_t)KR;
    cl_int e;
    cl_mem wimg = clCreateImage(aocl_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, t, &e);
    /* the same texels as a buffer (AOCL_CNN_WBUF=1 reads the weights through it) */
    void *wbuf = aocl_svm((size_t)KR * OCB * 16 + 64);
    if (envi("AOCL_CNN_W16", 0)) {          /* ocb-major copy: texel (ocb, k) at (ocb * KR + k) */
        uint16_t *t2 = malloc((size_t)KR * OCB * 16);
        for (int k = 0; k < KR; k++)
            for (int ob = 0; ob < OCB; ob++) memcpy(t2 + ((size_t)ob * KR + k) * 8, t + ((size_t)k * OCB + ob) * 8, 16);
        aocl_svm_write(wbuf, t2, (size_t)KR * OCB * 16);
        free(t2);
    } else
        aocl_svm_write(wbuf, t, (size_t)KR * OCB * 16);
    o->own[1] = wbuf;
    free(t);
    if (e != CL_SUCCESS) { fprintf(stderr, "aocl_cnn: weight image %dx%d: %d\n", OCB, KR, e); return 0; }
    o->img[0] = wimg;
    float *b = calloc((size_t)OCB * 8 + 8, sizeof(float));
    if (op->w[1] >= 0) {
        const uint8_t *bh = G->wh + op->w[1];
        const int h16 = (int)((op->ip[K3_IP_WF16] >> 1) & 1);
        for (int j = 0; j < OC; j++) b[j] = h16 ? (float)((const _Float16 *)bh)[j] : ((const float *)bh)[j];
    }
    float *bias = aocl_svm(((size_t)OCB * 8 + 8) * sizeof(float));
    aocl_svm_write(bias, b, ((size_t)OCB * 8 + 8) * sizeof(float));
    free(b);
    o->own[0] = bias;
    const int TP = envi("AOCL_CNN_TP", 4), HM = envi("AOCL_CNN_HM", 0), LW = envi("AOCL_CNN_LWS", 64);
    char d[512];
    snprintf(d, sizeof d, "-DKH=%d -DKW=%d -DSH=%d -DSW=%d -DPH=%d -DPW=%d -DTP=%d -DHM=%d -DHCH=%d -DACT=%d -DRES=%d -DRDIMG=%d -DPIL=%d",
             KH, KW, (int)P(9), (int)P(10), (int)P(11), (int)P(12), TP, HM, envi("AOCL_CNN_HCH", 4), act, res >= 0, c->rdimg,
             envi("AOCL_CNN_PIL", 1));
    if (envi("AOCL_CNN_WFIRST", 0)) strcat(d, " -DWFIRST=1");
    if (envi("AOCL_CNN_WNONE", 0)) strcat(d, " -DWSMP=smpw");
    const int ocf = envi("AOCL_CNN_OCFAST", 0);
    if (ocf) strcat(d, " -DOCFAST=1");
    if (envi("AOCL_CNN_DBG", 0)) snprintf(d + strlen(d), sizeof d - strlen(d), " -DDBG=%d", envi("AOCL_CNN_DBG", 0));   /* timing probes only */
    /* AOCL_CNN_WLOC=1: weights staged in local memory (cconvl), work-group LW pixel tiles x WLY channel blocks */
    const int wloc = envi("AOCL_CNN_WLOC", 0) && !ocf;
    size_t wl0 = 0, wl1 = 0;
    if (wloc) {
        const size_t g0 = (size_t)(OH * OW + TP - 1) / TP;
        wl0 = (size_t)LW < g0 ? (size_t)LW : g0;
        wl1 = (size_t)LW / wl0;
        if (wl1 > (size_t)OCB) wl1 = (size_t)OCB;
        if (wl1 < 1) wl1 = 1;
        snprintf(d + strlen(d), sizeof d - strlen(d), " -DWLY=%d", (int)wl1);
    }
    /* AOCL_CNN_K2=1: the exploration kernel cconv2 (no residual, HM 0 / 1); AOCL_CNN_XDEF: extra defines for it */
    const int k2 = envi("AOCL_CNN_K2", 0) && !wloc && res < 0 && HM != 2;
    if (envi("AOCL_CNN_WBUF", 0) && !wloc && !k2) strcat(d, " -DWBUF=1");
    if (envi("AOCL_CNN_W16", 0) && !wloc && !k2) strcat(d, " -DW16=1");
    const int sgw = envi("AOCL_CNN_SGW", 0) && !wloc && !k2 && !ocf;
    if (sgw) strcat(d, " -DSGW=1");
    if (loopic && !wloc && !k2 && !sgw) strcat(d, " -DLOOPIC=1");
    if (envi("AOCL_CNN_NOUNR", 0)) snprintf(d + strlen(d), sizeof d - strlen(d), " -DNOUNR=%d", envi("AOCL_CNN_NOUNR", 0));
    if (envi("AOCL_CNN_UNRI", 0)) snprintf(d + strlen(d), sizeof d - strlen(d), " -DUNRI=%d", envi("AOCL_CNN_UNRI", 0));
    if (envi("AOCL_CNN_HALFW", 0) && !wloc && !k2 && !sgw) strcat(d, " -DHALFW=1");
    if (k2 && getenv("AOCL_CNN_XDEF")) snprintf(d + strlen(d), sizeof d - strlen(d), " %s", getenv("AOCL_CNN_XDEF"));
    /* AOCL_CNN_KS=S (max S): split K over S work-items of a work-group (cconvk) when the plain launch has fewer
     * than AOCL_CNN_KSMIN (2048) work-items and each slice keeps >= 2 input-channel blocks */
    int KS = 1;
    const int ksmax = envi("AOCL_CNN_KS", 0);
    if (ksmax > 1 && !wloc && !k2 && !sgw && HM != 2) {
        const long fib = (long)((OH * OW + TP - 1) / TP) * OCB;
        while (KS * 2 <= ksmax && fib * KS * 2 <= envi("AOCL_CNN_KSMIN", 2048) && ICB / (KS * 2) >= 2) KS *= 2;
    }
    if (KS > 1) snprintf(d + strlen(d), sizeof d - strlen(d), " -DKS=%d -DKLW=%d", KS, LW);
    cl_kernel k = aocl_kernel("cnn", wloc ? "cconvl" : k2 ? "cconv2" : KS > 1 ? "cconvk" : "cconv", d);
    const chome hx = hof(c, op->in[0]), hy = hof(c, out), hr = res >= 0 ? hof(c, res) : hx;
    int a = 0;
    aocl_arg_mem(k, a++, rd(c, hx.ar));
    aocl_arg_i(k, a++, hx.row);
    aocl_arg_i(k, a++, IH);
    aocl_arg_i(k, a++, IW);
    aocl_arg_i(k, a++, c->ar[hx.ar].Wp);
    aocl_arg_i(k, a++, ICB);
    aocl_arg_mem(k, a++, wimg);
    aocl_arg_ptr(k, a++, bias);
    if (!wloc && !k2) aocl_arg_ptr(k, a++, wbuf);
    aocl_arg_mem(k, a++, rd(c, hr.ar));
    aocl_arg_i(k, a++, hr.row);
    aocl_arg_i(k, a++, c->ar[hr.ar].Wp);
    aocl_arg_mem(k, a++, c->ar[hy.ar].buf);
    aocl_arg_i(k, a++, hy.row);
    aocl_arg_i(k, a++, OH);
    aocl_arg_i(k, a++, OW);
    aocl_arg_i(k, a++, c->ar[hy.ar].Wp);
    if (wloc) {
        size_t g[2] = {(size_t)(OH * OW + TP - 1) / TP, (size_t)OCB}, l[2] = {wl0, wl1};
        aocl_add(o, k, 2, g, l);
    } else if (KS > 1) {                  /* (x, y) as add2 with LW / KS work-items, z = the KS slices */
        size_t g0 = ocf ? (size_t)OCB : (size_t)(OH * OW + TP - 1) / TP, g1 = ocf ? (size_t)(OH * OW + TP - 1) / TP : (size_t)OCB;
        size_t lw = (size_t)LW / KS, l0 = lw < g0 ? lw : g0, l1 = lw / l0;
        if (l1 > g1) l1 = g1;
        if (l1 < 1) l1 = 1;
        size_t g[3] = {g0, g1, (size_t)KS}, l[3] = {l0, l1, (size_t)KS};
        aocl_add(o, k, 3, g, l);
    } else if (sgw) {                     /* whole sub-groups along pixels: work-groups LW x 1 */
        size_t g[2] = {(size_t)(OH * OW + TP - 1) / TP, (size_t)OCB}, l[2] = {(size_t)LW, 1};
        aocl_add(o, k, 2, g, l);
    } else if (ocf) add2(o, k, (size_t)OCB, (size_t)(OH * OW + TP - 1) / TP, (size_t)LW);
    else add2(o, k, (size_t)(OH * OW + TP - 1) / TP, (size_t)OCB, (size_t)LW);
    o->impl = wloc ? "cconvl" : k2 ? "cconv2" : KS > 1 ? "cconvk" : "cconv";
    o->flops = 2.0 * OC * OH * OW * (double)IC * KH * KW;
    o->bytes = (double)IC * IH * IW * 2 + (double)OC * OH * OW * 2 * (res >= 0 ? 2 : 1) + (double)OC * IC * KH * KW * 2;
    return 1;
}

/* region op on arenas: kernel "cew" (copy / silu / add) */
static void prep_cew(cnn_t *c, aocl_op *o, int opc, int ta, int tb, int ty)
{
    char d[64];
    snprintf(d, sizeof d, "-DOPC=%d -DRDIMG=%d", opc, c->rdimg);
    cl_kernel k = aocl_kernel("cnn", "cew", d);
    const chome ha = hof(c, ta), hb = hof(c, tb >= 0 ? tb : ta), hy = hof(c, ty);
    const int rows = cb8(c->C[rbase(&c->G->g, ty, NULL) == ty ? ty : ty]) * c->H[ty], W = c->W[ty];
    int a = 0;
    aocl_arg_mem(k, a++, rd(c, ha.ar));
    aocl_arg_i(k, a++, ha.row);
    aocl_arg_i(k, a++, c->ar[ha.ar].Wp);
    aocl_arg_mem(k, a++, rd(c, hb.ar));
    aocl_arg_i(k, a++, hb.row);
    aocl_arg_i(k, a++, c->ar[hb.ar].Wp);
    aocl_arg_mem(k, a++, c->ar[hy.ar].buf);
    aocl_arg_i(k, a++, hy.row);
    aocl_arg_i(k, a++, c->ar[hy.ar].Wp);
    aocl_arg_i(k, a++, W);
    aocl_arg_i(k, a++, rows);
    add2(o, k, (size_t)W, (size_t)rows, 64);
    o->impl = opc == 0 ? "ccopy" : "cew";
    o->bytes += (double)rows * W * 16 * (tb >= 0 ? 3 : 2);
}

int aocl_cnn_prepare(aocl_graph *G)
{
    k3_graph *g = &G->g;
    cnn_t c0, *c = &c0;
    memset(c, 0, sizeof *c);
    c->G = G;
    c->nt = g->n_tensors;
    const int nt = c->nt;
    int **arrs[] = {&c->C, &c->H, &c->W, &c->isact, &c->base, &c->coff, &c->prod, &c->ncons, &c->cons1, &c->aliased, &c->isout, &c->mat};
    for (size_t q = 0; q < sizeof arrs / sizeof *arrs; q++) *arrs[q] = calloc(nt, sizeof(int));
    c->home = calloc(nt, sizeof(chome));
    for (int t = 0; t < nt; t++) { c->home[t].ar = -1; c->prod[t] = -1; c->cons1[t] = -1; }
    int ok = 1;
#define FAIL(why, a) do { ok = fail(why, a); goto done; } while (0)
    /* device: image views of buffers need cl_khr_image2d_from_buffer (pitch alignment > 0) */
    cl_uint pa = 0;
    size_t mh = 0;
    clGetDeviceInfo(aocl_dev, CL_DEVICE_IMAGE_PITCH_ALIGNMENT, sizeof pa, &pa, NULL);
    clGetDeviceInfo(aocl_dev, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof mh, &mh, NULL);
    c->pitch_px = pa ? (int)pa : 1;
    c->rdimg = pa > 0 && !envi("AOCL_CNN_BUF", 0);
    c->maxh = mh ? (mh < 16384 ? mh : 16384) : 16384;
    for (int t = 0; t < g->n_out; t++) c->isout[g->outputs[t]] = 1;
    for (int t = 0; t < nt; t++)
        if (g->t[t].kind == TK_ALIAS) c->aliased[rbase(g, t, NULL)] = 1;
    /* 1. op kinds, act tensors, producers / consumers */
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        switch (op->kind) {
        case K_CAST:
            if (is_import(g, op)) { c->isact[op->out[0]] = 1; break; }
            if (is_export(g, op)) { c->isact[op->in[0]] = 1; break; }
            FAIL("cast kind", i);
        case K_CONV2D:
            if (P(0) != 1 || P(13) != 1 || P(14) != 1 || !((op->ip[K3_IP_WF16]) & 1)) FAIL("conv shape / weights", i);
            break;
        case K_MAXPOOL2D:
            if (P(0) != 1 || P(12) != 1 || P(13) != 1 || P(14) != 0) FAIL("maxpool", i);
            break;
        case K_CATN:
            if (P(1) != 1) FAIL("catn outer", i);
            break;
        case K_SILU: case K_ADD: case K_UPSAMPLE_NEAREST:
            break;
        default:
            FAIL(k3_kind_names[op->kind], i);
        }
        if (op->kind != K_CAST) {
            for (int j = 0; j < op->nin; j++) c->isact[op->in[j]] = 1;
            for (int j = 0; j < op->nout; j++) c->isact[op->out[j]] = 1;
        }
        for (int j = 0; j < op->nin; j++) {
            int t = op->in[j];
            if (!c->ncons[t]) c->cons1[t] = i;
            c->ncons[t]++;
            int b = rbase(g, t, NULL);
            if (b != t) c->ncons[b]++;
        }
        for (int j = 0; j < op->nout; j++) c->prod[op->out[j]] = i;
    }
    for (int t = 0; t < nt; t++)
        if (c->isact[t]) {
            if (g->t[t].dtype != DT_F16) FAIL("act dtype", t);
            if (c->isout[t]) FAIL("act tensor is a graph output", t);
            if (g->t[t].kind == TK_CONST) FAIL("const act", t);
            if (g->t[t].kind == TK_ALIAS) c->isact[rbase(g, t, NULL)] = 1;
        }
    /* 2. shapes (C, H, W) by propagation */
    for (int pass = 0; pass < 64; pass++) {
        int chg = 0, good = 1;
        for (int i = 0; i < g->n_ops; i++) {
            k3_op *op = &g->ops[i];
            switch (op->kind) {
            case K_CONV2D:
                good &= setshape(c, op->in[0], (int)P(1), (int)P(2), (int)P(3), &chg);
                good &= setshape(c, op->out[0], (int)P(4), (int)P(5), (int)P(6), &chg);
                break;
            case K_MAXPOOL2D:
                good &= setshape(c, op->in[0], (int)P(1), (int)P(2), (int)P(3), &chg);
                good &= setshape(c, op->out[0], (int)P(1), (int)P(4), (int)P(5), &chg);
                break;
            case K_UPSAMPLE_NEAREST:
                good &= setshape(c, op->in[0], (int)P(0), (int)P(1), (int)P(2), &chg);
                good &= setshape(c, op->out[0], (int)P(0), (int)P(3), (int)P(4), &chg);
                break;
            case K_SILU:
                good &= copyshape(c, op->in[0], op->out[0], &chg);
                break;
            case K_ADD:
                good &= copyshape(c, op->in[0], op->out[0], &chg);
                good &= copyshape(c, op->in[1], op->out[0], &chg);
                good &= copyshape(c, op->in[0], op->in[1], &chg);
                break;
            case K_CATN: {
                int H = c->H[op->out[0]], W = c->W[op->out[0]];
                for (int j = 0; j < op->nin && !H; j++) { H = c->H[op->in[j]]; W = c->W[op->in[j]]; }
                if (!H) break;
                int64_t ct = 0;
                for (int j = 0; j < (int)P(0); j++) {
                    good &= setshape(c, op->in[j], (int)P(3 + j), H, W, &chg);
                    ct += P(3 + j);
                }
                good &= setshape(c, op->out[0], (int)ct, H, W, &chg);
                break;
            }
            default:
                break;
            }
        }
        for (int t = 0; t < nt; t++)                   /* aliases <-> bases share H, W */
            if (c->isact[t] && g->t[t].kind == TK_ALIAS) {
                int b = rbase(g, t, NULL);
                if (c->H[t]) good &= sethw(c, b, c->H[t], c->W[t], &chg);
                if (c->H[b]) good &= sethw(c, t, c->H[b], c->W[b], &chg);
            }
        if (!good) FAIL("shape conflict", pass);
        if (!chg) break;
    }
    for (int t = 0; t < nt; t++)
        if (c->isact[t]) {
            if (!c->H[t]) FAIL("act shape unknown", t);
            if ((int64_t)c->C[t] * c->H[t] * c->W[t] != g->t[t].nelem) FAIL("act nelem", t);
            if (g->t[t].kind == TK_ALIAS) {
                int64_t off;
                int b = rbase(g, t, &off);
                const int64_t hw = (int64_t)c->H[b] * c->W[b];
                if (off % (hw * 8)) FAIL("alias channel offset not a multiple of 8", t);
            }
        }
    /* 3. fusion: conv -> silu -> add chains; per conv the tensor it writes (wr), the residual it adds, act flag */
    int *wr = calloc(g->n_ops, sizeof(int)), *res = calloc(g->n_ops, sizeof(int)), *act = calloc(g->n_ops, sizeof(int)),
        *nop = calloc(g->n_ops, sizeof(int)), *cp = calloc((size_t)g->n_ops * K3_NIN, sizeof(int));
    const int nofuse = envi("AOCL_CNN_NOFUSE", 0);
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        res[i] = -1;
        if (op->kind != K_CONV2D) continue;
        int y = op->out[0];
        wr[i] = y;
        if (nofuse) continue;
        if (c->ncons[y] == 1 && !c->aliased[y] && !c->isout[y] && g->ops[c->cons1[y]].kind == K_SILU) {
            int s = c->cons1[y];
            nop[s] = 1;
            act[i] = 1;
            y = wr[i] = g->ops[s].out[0];
        }
        if (c->ncons[y] == 1 && !c->aliased[y] && !c->isout[y] && g->ops[c->cons1[y]].kind == K_ADD) {
            int ad = c->cons1[y];
            k3_op *aop = &g->ops[ad];
            int r = aop->in[0] == y ? aop->in[1] : aop->in[0];
            int rp = c->prod[rbase(g, r, NULL)];
            if (rp < i && r != y) {
                nop[ad] = 1;
                res[i] = r;
                wr[i] = aop->out[0];
            }
        }
    }
    /* materialised tensors: written by some kernel (or a catn output) */
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        if (nop[i]) continue;
        if (op->kind == K_CONV2D) c->mat[rbase(g, wr[i], NULL)] = 1;
        else if (op->kind != K_CAST || is_import(g, op))
            for (int j = 0; j < op->nout; j++) c->mat[rbase(g, op->out[j], NULL)] = 1;
    }
    /* 4. storage: catn inputs at their channel offsets in the concat's rows (outer concats first) */
    for (int i = g->n_ops - 1; i >= 0; i--) {
        k3_op *op = &g->ops[i];
        if (op->kind != K_CATN) continue;
        int64_t offo;
        const int O = op->out[0], bO = rbase(g, O, &offo);
        if (c->home[bO].ar < 0 && !newgroup(c, bO)) FAIL("arena", i);
        const int hwO = c->H[bO] * c->W[bO], co = (int)(offo / hwO);
        int cpos = 0;
        for (int j = 0; j < (int)P(0); j++) {
            int64_t off;
            const int t = op->in[j], b = rbase(g, t, &off), a = (int)(off / ((int64_t)c->H[b] * c->W[b]));
            const int st = co + cpos - a;                /* channel of b's first channel inside bO */
            const chome want = {c->home[bO].ar, c->home[bO].row + (st >= 0 ? st / 8 : 0) * c->H[bO]};
            if ((co + cpos) % 8 || st < 0 || st % 8 || st + c->C[b] > c->C[bO] || c->H[b] != c->H[bO] || c->W[b] != c->W[bO])
                cp[i * K3_NIN + j] = 1;
            else if (c->home[b].ar < 0)
                c->home[b] = want;
            else if (c->home[b].ar != want.ar || c->home[b].row != want.row)
                cp[i * K3_NIN + j] = 1;
            if (cp[i * K3_NIN + j] && (co + cpos) % 8) FAIL("concat offset not a multiple of 8", i);
            cpos += (int)P(3 + j);
        }
    }
    for (int t = 0; t < nt; t++)
        if (c->isact[t] && g->t[t].kind != TK_ALIAS && c->mat[t] && c->home[t].ar < 0 && !newgroup(c, t)) FAIL("arena", t);
    /* 5. arenas: zeroed buffers (+ image views) */
    for (int a = 0; a < c->nar; a++) {
        carena *A = &c->ar[a];
        A->Wp = (int)rupz((size_t)A->W, (size_t)c->pitch_px);
        const size_t bytes = (size_t)A->rows * A->Wp * 16 + 256;
        cl_int e;
        A->buf = clCreateBuffer(aocl_ctx, CL_MEM_READ_WRITE, bytes, NULL, &e);
        if (e != CL_SUCCESS) FAIL("arena buffer", e);
        const cl_uint z = 0;
        clEnqueueFillBuffer(aocl_q, A->buf, &z, sizeof z, 0, bytes, 0, NULL, NULL);
        if (c->rdimg) {
            cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32};
            cl_image_desc ds;
            memset(&ds, 0, sizeof ds);
            ds.image_type = CL_MEM_OBJECT_IMAGE2D;
            ds.image_width = (size_t)A->W;
            ds.image_height = (size_t)A->rows;
            ds.image_row_pitch = (size_t)A->Wp * 16;
            ds.mem_object = A->buf;
            A->img = clCreateImage(aocl_ctx, CL_MEM_READ_ONLY, &fm, &ds, NULL, &e);
            if (e != CL_SUCCESS) FAIL("arena image view", e);
        }
    }
    /* 6. kernels, op by op */
    for (int i = 0; i < g->n_ops && ok; i++) {
        k3_op *op = &g->ops[i];
        aocl_op *o = &G->ao[i];
        memset(o, 0, sizeof *o);
        o->gpu = 1;
        if (nop[i]) { o->gpu = 2; o->impl = "fused"; continue; }
        switch (op->kind) {
        case K_CAST: {
            char d[128];
            if (is_import(g, op)) {
                const int y = op->out[0];
                const chome hy = hof(c, y);
                snprintf(d, sizeof d, "-DT0=float -DRDIMG=%d", c->rdimg);
                cl_kernel k = aocl_kernel("cnn", "cimport", d);
                int a = 0;
                aocl_arg_ptr(k, a++, g->t[op->in[0]].data);
                aocl_arg_i(k, a++, c->C[y]);
                aocl_arg_i(k, a++, c->H[y]);
                aocl_arg_i(k, a++, c->W[y]);
                aocl_arg_mem(k, a++, c->ar[hy.ar].buf);
                aocl_arg_i(k, a++, hy.row);
                aocl_arg_i(k, a++, c->ar[hy.ar].Wp);
                add2(o, k, (size_t)c->W[y], (size_t)cb8(c->C[y]) * c->H[y], 64);
                o->impl = "cimport";
            } else {
                const int x = op->in[0];
                const chome hx = hof(c, x);
                snprintf(d, sizeof d, "-DU0=float -DRDIMG=%d", c->rdimg);
                cl_kernel k = aocl_kernel("cnn", "cexport", d);
                int a = 0;
                aocl_arg_mem(k, a++, rd(c, hx.ar));
                aocl_arg_i(k, a++, hx.row);
                aocl_arg_i(k, a++, c->ar[hx.ar].Wp);
                aocl_arg_i(k, a++, c->C[x]);
                aocl_arg_i(k, a++, c->H[x]);
                aocl_arg_i(k, a++, c->W[x]);
                aocl_arg_ptr(k, a++, g->t[op->out[0]].data);
                add2(o, k, (size_t)c->W[x], (size_t)cb8(c->C[x]) * c->H[x], 64);
                o->impl = "cexport";
            }
            o->bytes = (double)aocl_tbytes(G, op->in[0]) + (double)aocl_tbytes(G, op->out[0]);
            break;
        }
        case K_CONV2D:
            if (!prep_cconv(c, i, wr[i], res[i], act[i])) FAIL("conv kernel", i);
            break;
        case K_SILU:
            prep_cew(c, o, 14, op->in[0], -1, op->out[0]);
            break;
        case K_ADD:
            prep_cew(c, o, 1, op->in[0], op->in[1], op->out[0]);
            break;
        case K_CATN: {
            int cpos = 0;
            int64_t offo;
            const int bO = rbase(g, op->out[0], &offo);
            const int co = (int)(offo / ((int64_t)c->H[bO] * c->W[bO]));
            o->gpu = 2;
            o->impl = "catn0";
            for (int j = 0; j < (int)P(0); j++) {
                if (cp[i * K3_NIN + j]) {
                    /* copy input j to its rows of the concat: a cew copy from the input's storage */
                    char d[64];
                    snprintf(d, sizeof d, "-DOPC=0 -DRDIMG=%d", c->rdimg);
                    cl_kernel k = aocl_kernel("cnn", "cew", d);
                    const int t = op->in[j];
                    const chome hx = hof(c, t);
                    const int row = c->home[bO].row + (co + cpos) / 8 * c->H[bO], rows = cb8(c->C[t]) * c->H[t];
                    int a = 0;
                    aocl_arg_mem(k, a++, rd(c, hx.ar));
                    aocl_arg_i(k, a++, hx.row);
                    aocl_arg_i(k, a++, c->ar[hx.ar].Wp);
                    aocl_arg_mem(k, a++, rd(c, hx.ar));
                    aocl_arg_i(k, a++, hx.row);
                    aocl_arg_i(k, a++, c->ar[hx.ar].Wp);
                    aocl_arg_mem(k, a++, c->ar[c->home[bO].ar].buf);
                    aocl_arg_i(k, a++, row);
                    aocl_arg_i(k, a++, c->ar[c->home[bO].ar].Wp);
                    aocl_arg_i(k, a++, c->W[t]);
                    aocl_arg_i(k, a++, rows);
                    add2(o, k, (size_t)c->W[t], (size_t)rows, 64);
                    o->gpu = 1;
                    o->impl = "ccopy";
                    o->bytes += (double)rows * c->W[t] * 32;
                }
                cpos += (int)P(3 + j);
            }
            break;
        }
        case K_MAXPOOL2D: case K_UPSAMPLE_NEAREST: {
            const int x = op->in[0], y = op->out[0];
            const chome hx = hof(c, x), hy = hof(c, y);
            char d[64];
            snprintf(d, sizeof d, "-DRDIMG=%d", c->rdimg);
            const int mp = op->kind == K_MAXPOOL2D;
            cl_kernel k = aocl_kernel("cnn", mp ? "cpool" : "cups", d);
            int a = 0;
            aocl_arg_mem(k, a++, rd(c, hx.ar));
            aocl_arg_i(k, a++, hx.row);
            aocl_arg_i(k, a++, c->ar[hx.ar].Wp);
            aocl_arg_i(k, a++, c->H[x]);
            aocl_arg_i(k, a++, c->W[x]);
            aocl_arg_mem(k, a++, c->ar[hy.ar].buf);
            aocl_arg_i(k, a++, hy.row);
            aocl_arg_i(k, a++, c->ar[hy.ar].Wp);
            aocl_arg_i(k, a++, c->H[y]);
            aocl_arg_i(k, a++, c->W[y]);
            aocl_arg_i(k, a++, cb8(c->C[y]) * c->H[y]);
            if (mp) for (int q = 6; q <= 11; q++) aocl_arg_i(k, a++, (int)P(q));
            add2(o, k, (size_t)c->W[y], (size_t)cb8(c->C[y]) * c->H[y], 64);
            o->impl = mp ? "cpool" : "cups";
            o->bytes = (double)aocl_tbytes(G, x) + (double)aocl_tbytes(G, y);
            break;
        }
        default:
            FAIL("kind", i);
        }
    }
    if (ok) {
        int rows = 0;
        size_t mem = 0;
        for (int a = 0; a < c->nar; a++) { rows += c->ar[a].rows; mem += (size_t)c->ar[a].rows * c->ar[a].Wp * 16; }
        int ncp = 0, nf = 0;
        for (int i = 0; i < g->n_ops; i++) { nf += nop[i]; for (int j = 0; j < K3_NIN; j++) ncp += cp[i * K3_NIN + j]; }
        printf("AOCL_CNN %s arenas=%d rows=%d mem_kb=%zu fused_ops=%d concat_copies=%d rdimg=%d pitch_px=%d tp=%d hm=%d\n", G->tag,
               c->nar, rows, mem >> 10, nf, ncp, c->rdimg, c->pitch_px, envi("AOCL_CNN_TP", 4), envi("AOCL_CNN_HM", 0));
    }
    free(wr); free(res); free(act); free(nop); free(cp);
done:
    for (size_t q = 0; q < sizeof arrs / sizeof *arrs; q++) free(*arrs[q]);
    free(c->home);
    if (!ok) {
        for (int i = 0; i < g->n_ops; i++) memset(&G->ao[i], 0, sizeof(aocl_op));
        /* arenas / images of a failed attempt are leaked (prepare runs once per graph) */
    }
    return ok;
#undef FAIL
}
