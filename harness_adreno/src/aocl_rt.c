/* aocl runtime: OpenCL context, program cache, plan loader (SVM tensors), dispatch, CPU fallback. See aocl.h. */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "aocl.h"
#include "kernels_cl.h"                 /* aocl_cl_src: kernels.cl as a string (Makefile) */

cl_context aocl_ctx;
cl_device_id aocl_dev;
cl_command_queue aocl_q;
int aocl_prof, aocl_verbose;
static cl_platform_id g_plat;

__attribute__((weak)) const char *k3_kind_names[K_NKINDS] = {
    "view", "strided_copy", "catn", "ewise1", "ewise2", "mul_scalar", "add", "softmax", "layer_norm",
    "rms_norm", "rope_half", "silu_mul", "gelu_exact", "linear", "bmm_strided", "conv2d", "index_select",
    "quantize_rows_s8", "linear_dq_s8", "linear3_dq_s8", "linear_dq_add_s8", "gelu", "ewise_scalar",
    "silu", "relu", "matmul", "layer_norm_noaffine", "attention", "softmax_dim", "mean_dim", "sum_dim",
    "softplus", "tanh", "mul", "sdpa", "conv_transpose2d", "sigmoid", "im2col",
    "cast", "maxpool2d", "upsample_nearest", "gather", "conv2d_grouped", "cumsum", "strided_scatter", "reduce",
    "topk", "row_gather", "msda", "wattn"};

#define CK(e, what) do { cl_int _e = (e); if (_e != CL_SUCCESS) { fprintf(stderr, "aocl: %s failed: %d\n", what, _e); exit(4); } } while (0)

double aocl_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

int aocl_init(void)
{
    cl_platform_id ps[8];
    cl_uint np = 0;
    CK(clGetPlatformIDs(8, ps, &np), "clGetPlatformIDs");
    const char *want = getenv("AOCL_PLATFORM");
    g_plat = ps[0];
    for (cl_uint i = 0; i < np; i++) {
        char nm[256] = "";
        clGetPlatformInfo(ps[i], CL_PLATFORM_NAME, sizeof nm, nm, NULL);
        if ((want && strstr(nm, want)) || (!want && strstr(nm, "QUALCOMM"))) { g_plat = ps[i]; break; }
    }
    /* AOCL_ANYDEV=1: any device type (functional checks on a CPU OpenCL such as PoCL) */
    CK(clGetDeviceIDs(g_plat, getenv("AOCL_ANYDEV") ? CL_DEVICE_TYPE_ALL : CL_DEVICE_TYPE_GPU, 1, &aocl_dev, NULL), "clGetDeviceIDs");
    cl_int e;
    /* AOCL_PERF_HINT=high|normal|low: cl_qcom_perf_hint context property (CL_CONTEXT_PERF_HINT_QCOM 0x40C2, HIGH 0x40C3,
     * NORMAL 0x40C4, LOW 0x40C5): asks the GPU DCVS for a clock level for this context (periodic jobs otherwise start at
     * the governor's idle clock); falls back to no hint if the driver rejects it */
    const char *ph = getenv("AOCL_PERF_HINT");
    aocl_ctx = NULL;
    if (ph) {
        cl_context_properties cp[] = {0x40C2, !strcmp(ph, "high") ? 0x40C3 : !strcmp(ph, "low") ? 0x40C5 : 0x40C4, 0};
        aocl_ctx = clCreateContext(cp, 1, &aocl_dev, NULL, NULL, &e);
        printf("AOCL_PERF_HINT %s: %s (%d)\n", ph, e == CL_SUCCESS ? "set" : "rejected", e);
        if (e != CL_SUCCESS) aocl_ctx = NULL;
    }
    if (!aocl_ctx) aocl_ctx = clCreateContext(NULL, 1, &aocl_dev, NULL, NULL, &e);
    CK(e, "clCreateContext");
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    aocl_q = clCreateCommandQueueWithProperties(aocl_ctx, aocl_dev, aocl_prof ? qp : NULL, &e);
    CK(e, "clCreateCommandQueue");
    char dn[256] = "", dv[256] = "";
    clGetDeviceInfo(aocl_dev, CL_DEVICE_NAME, sizeof dn, dn, NULL);
    clGetDeviceInfo(aocl_dev, CL_DRIVER_VERSION, sizeof dv, dv, NULL);
    printf("AOCL_DEVICE %s | %s\n", dn, dv);
    return 0;
}

/* ---- programs: sections of kernels.cl ("//@@ name"), each built with the "common" section in front -------- */
typedef struct { char key[512]; cl_program p; } prog_ent;
static prog_ent g_progs[256];
static int g_nprogs;

static char *section(const char *name)
{
    char tag[96];
    snprintf(tag, sizeof tag, "//@@ %s\n", name);
    const char *s = strstr(aocl_cl_src, tag);
    if (!s) { fprintf(stderr, "aocl: no kernel section %s\n", name); exit(4); }
    s += strlen(tag);
    const char *e = strstr(s, "//@@ ");
    size_t n = e ? (size_t)(e - s) : strlen(s);
    char *r = malloc(n + 1);
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}

static uint64_t fnv(const char *s, uint64_t h)
{
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

static cl_program build(const char *sec, const char *defines)
{
    char *common = section("common"), *body = section(sec);
    size_t n = strlen(common) + strlen(body) + 2;
    char *src = malloc(n);
    snprintf(src, n, "%s\n%s", common, body);
    char opts[1024];
    /* -qcom-enable-aggressive-coalescing (pass 2): gemm8 137 -> 145 GFLOP/s, every model 4-8 % faster, same numerics;
     * AOCL_NOCOAL=1 drops it */
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 %s %s %s", getenv("AOCL_NOCOAL") ? "" : "-qcom-enable-aggressive-coalescing",
             defines ? defines : "", getenv("AOCL_CL_OPTS") ? getenv("AOCL_CL_OPTS") : "");
    char dv[256] = "";
    clGetDeviceInfo(aocl_dev, CL_DRIVER_VERSION, sizeof dv, dv, NULL);
    uint64_t h = fnv(dv, fnv(opts, fnv(src, 1469598103934665603ull)));
    char dir[512], path[600];
    const char *home = getenv("HOME");
    snprintf(dir, sizeof dir, "%s", getenv("AOCL_CACHE") ? getenv("AOCL_CACHE") : home ? home : "/tmp");
    if (!getenv("AOCL_CACHE")) { strncat(dir, "/.cache", sizeof dir - strlen(dir) - 1); mkdir(dir, 0755); strncat(dir, "/aocl", sizeof dir - strlen(dir) - 1); }
    mkdir(dir, 0755);
    snprintf(path, sizeof path, "%s/%016llx.bin", dir, (unsigned long long)h);
    cl_int e;
    cl_program p = NULL;
    FILE *f = getenv("AOCL_NOCACHE") ? NULL : fopen(path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        size_t bn = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        unsigned char *bin = malloc(bn);
        if (fread(bin, 1, bn, f) == bn) {
            cl_int bs;
            p = clCreateProgramWithBinary(aocl_ctx, 1, &aocl_dev, &bn, (const unsigned char **)&bin, &bs, &e);
            if (e != CL_SUCCESS || bs != CL_SUCCESS || clBuildProgram(p, 1, &aocl_dev, opts, NULL, NULL) != CL_SUCCESS) {
                if (p) clReleaseProgram(p);
                p = NULL;
            }
        }
        free(bin);
        fclose(f);
    }
    if (!p) {
        const char *s = src;
        p = clCreateProgramWithSource(aocl_ctx, 1, &s, NULL, &e);
        CK(e, "clCreateProgramWithSource");
        double t0 = aocl_now_ms();
        e = clBuildProgram(p, 1, &aocl_dev, opts, NULL, NULL);
        size_t ln = 0;
        clGetProgramBuildInfo(p, aocl_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ln);
        char *log = malloc(ln + 1);
        clGetProgramBuildInfo(p, aocl_dev, CL_PROGRAM_BUILD_LOG, ln, log, NULL);
        log[ln] = 0;
        if (e != CL_SUCCESS) {
            fprintf(stderr, "aocl: build of section %s (%s) failed: %d\n%s\n", sec, opts, e, log);
            exit(4);
        }
        if (aocl_verbose) printf("AOCL_BUILD %s [%s] %.0f ms%s%s\n", sec, opts, aocl_now_ms() - t0, ln > 2 ? " log: " : "", ln > 2 ? log : "");
        free(log);
        size_t bn = 0;
        clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof bn, &bn, NULL);
        if (bn) {
            unsigned char *bin = malloc(bn);
            clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bin, &bin, NULL);
            char tmp[640];
            snprintf(tmp, sizeof tmp, "%s.%d", path, (int)getpid());
            FILE *o = fopen(tmp, "wb");
            if (o) { fwrite(bin, 1, bn, o); fclose(o); rename(tmp, path); }
            free(bin);
        }
    }
    free(common);
    free(body);
    free(src);
    return p;
}

cl_kernel aocl_kernel(const char *sec, const char *name, const char *defines)
{
    char key[512];
    snprintf(key, sizeof key, "%s|%s", sec, defines ? defines : "");
    cl_program p = NULL;
    for (int i = 0; i < g_nprogs; i++)
        if (!strcmp(g_progs[i].key, key)) { p = g_progs[i].p; break; }
    if (!p) {
        if (g_nprogs == 256) { fprintf(stderr, "aocl: program cache full\n"); exit(4); }
        p = build(sec, defines);
        snprintf(g_progs[g_nprogs].key, sizeof g_progs[g_nprogs].key, "%s", key);
        g_progs[g_nprogs++].p = p;
    }
    cl_int e;
    cl_kernel k = clCreateKernel(p, name, &e);
    if (e != CL_SUCCESS) { fprintf(stderr, "aocl: kernel %s in %s: %d\n", name, sec, e); exit(4); }
    if (getenv("AOCL_KINFO")) {             /* per-fibre footprint: the A623 reports registers as private memory */
        size_t wg = 0;
        cl_ulong pm = 0;
        clGetKernelWorkGroupInfo(k, aocl_dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
        clGetKernelWorkGroupInfo(k, aocl_dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
        printf("AOCL_KINFO %s %s priv=%llu wgmax=%zu [%s]\n", sec, name, (unsigned long long)pm, wg, defines ? defines : "");
    }
    return k;
}

/* ---- memory ------------------------------------------------------------------------------------------------- */
void *aocl_svm(size_t bytes)
{
    bytes = (bytes + 255) & ~(size_t)127;
    void *p = clSVMAlloc(aocl_ctx, CL_MEM_READ_WRITE, bytes, 128);
    if (!p) { fprintf(stderr, "aocl: clSVMAlloc(%zu) failed\n", bytes); exit(4); }
    CK(clEnqueueSVMMemFill(aocl_q, p, "\0\0\0\0", 4, bytes, 0, NULL, NULL), "SVMMemFill");
    return p;
}
void aocl_svm_write(void *dst, const void *src, size_t n)
{
    CK(clEnqueueSVMMemcpy(aocl_q, CL_TRUE, dst, src, n, 0, NULL, NULL), "SVMMemcpy write");
}
void aocl_svm_read(void *dst, const void *src, size_t n)
{
    CK(clEnqueueSVMMemcpy(aocl_q, CL_TRUE, dst, src, n, 0, NULL, NULL), "SVMMemcpy read");
}
void aocl_arg_ptr(cl_kernel k, int i, const void *p) { CK(clSetKernelArgSVMPointer(k, (cl_uint)i, p), "SetKernelArgSVMPointer"); }
void aocl_arg_i(cl_kernel k, int i, int v) { CK(clSetKernelArg(k, (cl_uint)i, sizeof v, &v), "SetKernelArg int"); }
void aocl_arg_f(cl_kernel k, int i, float v) { CK(clSetKernelArg(k, (cl_uint)i, sizeof v, &v), "SetKernelArg float"); }
void aocl_arg_mem(cl_kernel k, int i, cl_mem m) { CK(clSetKernelArg(k, (cl_uint)i, sizeof m, &m), "SetKernelArg mem"); }
void aocl_arg_local(cl_kernel k, int i, size_t b) { CK(clSetKernelArg(k, (cl_uint)i, b, NULL), "SetKernelArg local"); }

void aocl_add(aocl_op *o, cl_kernel k, int dims, const size_t *gws, const size_t *lws)
{
    if (o->nk == AOCL_MAXK) { fprintf(stderr, "aocl: too many kernels in one op\n"); exit(4); }
    int i = o->nk++;
    o->k[i] = k;
    o->dims[i] = (cl_uint)dims;
    o->uselws[i] = lws != NULL;
    for (int d = 0; d < 3; d++) {
        size_t l = lws && d < dims ? lws[d] : 1;
        size_t gg = d < dims ? gws[d] : 1;
        if (lws) gg = (gg + l - 1) / l * l;          /* round the global size up to the work-group */
        o->gws[i][d] = gg;
        o->lws[i][d] = l;
    }
}

size_t aocl_tbytes(aocl_graph *G, int id) { return (size_t)G->g.t[id].nelem * k3_esz(G->g.t[id].dtype); }

/* ---- loading -------------------------------------------------------------------------------------------------- */
static void *read_file(const char *path, int64_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "aocl: cannot open %s: %s\n", path, strerror(errno)); exit(2); }
    fseek(f, 0, SEEK_END);
    int64_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (size_t)((n + 63) & ~63ll) + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "aocl: short read %s\n", path); exit(2); }
    fclose(f);
    if (size) *size = n;
    return p;
}

aocl_graph *aocl_load(const char *plan, const char *wb, const char *cb, const char *tag)
{
    aocl_graph *G = calloc(1, sizeof *G);
    k3_graph *g = &G->g;
    snprintf(G->tag, sizeof G->tag, "%s", tag);
    int64_t nbytes;
    int64_t *w = read_file(plan, &nbytes);
    if (w[0] != 0x4D424B3349520001ll) { fprintf(stderr, "aocl: %s is not a plan\n", plan); exit(2); }
    g->n_tensors = (int)w[1];
    g->n_ops = (int)w[2];
    g->n_in = (int)w[3];
    g->n_out = (int)w[4];
    int64_t wbytes = w[5], cbytes = w[6];
    int64_t *p = w + 7;
    uint8_t *wh = read_file(wb, &g->wbytes), *ch = read_file(cb, &g->cbytes);
    if (g->wbytes != wbytes || g->cbytes != cbytes) { fprintf(stderr, "aocl: blob sizes do not match the plan\n"); exit(2); }
    G->wsvm = aocl_svm((size_t)wbytes + 64);
    G->csvm = aocl_svm((size_t)cbytes + 64);
    if (wbytes) aocl_svm_write(G->wsvm, wh, (size_t)wbytes);
    if (cbytes) aocl_svm_write(G->csvm, ch, (size_t)cbytes);
    G->wh = wh;
    G->chost = ch;
    g->wblob = G->wsvm;
    g->cblob = G->csvm;
    g->t = calloc(g->n_tensors, sizeof(k3_tensor));
    G->base = calloc(g->n_tensors, sizeof(void *));
    G->bsize = calloc(g->n_tensors, sizeof(size_t));
    for (int i = 0; i < g->n_tensors; i++, p += 5) {
        k3_tensor *t = &g->t[i];
        t->dtype = (int)p[0];
        t->kind = (int)p[1];
        t->nelem = p[2];
        t->a = p[3];
        t->b = p[4];
    }
    g->inputs = malloc(sizeof(int) * g->n_in);
    g->outputs = malloc(sizeof(int) * g->n_out);
    for (int i = 0; i < g->n_in; i++) g->inputs[i] = (int)*p++;
    for (int i = 0; i < g->n_out; i++) g->outputs[i] = (int)*p++;
    for (int i = 0; i < g->n_tensors; i++) {
        k3_tensor *t = &g->t[i];
        if (t->kind == TK_BUF) {
            size_t sz = ((size_t)t->nelem * k3_esz(t->dtype) + 127) & ~(size_t)63;
            t->data = aocl_svm(sz);
            G->base[i] = t->data;
            G->bsize[i] = sz;
        } else if (t->kind == TK_CONST) {
            t->data = g->cblob + t->a;
            G->base[i] = G->csvm;
            G->bsize[i] = (size_t)cbytes + 64;
        }
    }
    for (int i = 0; i < g->n_tensors; i++) {
        k3_tensor *t = &g->t[i];
        if (t->kind == TK_ALIAS) {
            t->data = (uint8_t *)g->t[t->a].data + t->b * k3_esz(g->t[t->a].dtype);
            G->base[i] = G->base[t->a];
            G->bsize[i] = G->bsize[t->a];
        }
    }
    g->ops = calloc(g->n_ops, sizeof(k3_op));
    for (int i = 0; i < g->n_ops; i++, p += K3_OPW) {
        k3_op *op = &g->ops[i];
        const int64_t *q = p;
        op->kind = (int)q[0];
        op->nin = (int)q[1];
        op->nout = (int)q[2];
        q += 3;
        for (int j = 0; j < K3_NIN; j++) op->in[j] = (int)q[j];
        q += K3_NIN;
        for (int j = 0; j < K3_NOUT; j++) op->out[j] = (int)q[j];
        q += K3_NOUT;
        for (int j = 0; j < K3_NW; j++) {
            op->w[j] = q[j];
            op->wp[j] = q[j] >= 0 ? g->wblob + q[j] : NULL;
        }
        q += K3_NW;
        memcpy(op->ip, q, sizeof(op->ip));
        q += K3_NIP;
        memcpy(op->fp, q, sizeof(op->fp));
        op->f16 = k3_op_is_f16(g, op);
    }
    free(w);
    G->ao = calloc(g->n_ops, sizeof(aocl_op));
    G->prof_ns = calloc(g->n_ops, sizeof(double));
    return G;
}

static int g_force_cpu_mask_set;
static uint64_t g_cpu_kinds;            /* AOCL_CPU_KINDS=hex: kinds forced onto the CPU reference (debug) */

void aocl_prepare(aocl_graph *G)
{
    if (!g_force_cpu_mask_set) {
        g_force_cpu_mask_set = 1;
        if (getenv("AOCL_CPU_KINDS")) g_cpu_kinds = strtoull(getenv("AOCL_CPU_KINDS"), NULL, 16);
    }
    int ngpu = 0, ncpu = 0;
    char miss[2048] = "";
    double t0 = aocl_now_ms();
    /* pass 3: the fused CNN path re-plans the whole graph when every op is a CNN op it covers (aocl_cnn.c) */
    if (getenv("AOCL_CNN") && atoi(getenv("AOCL_CNN")) && !g_cpu_kinds && aocl_cnn_prepare(G)) {
        clFinish(aocl_q);
        int nn = 0;
        for (int i = 0; i < G->g.n_ops; i++) nn += G->ao[i].gpu == 2;
        G->nfallback = 0;
        printf("AOCL_PREPARE %s ops=%d gpu=%d cpu=0 fused_noop=%d cnn=1 prep_ms=%.0f\n", G->tag, G->g.n_ops, G->g.n_ops - nn, nn,
               aocl_now_ms() - t0);
        return;
    }
    for (int i = 0; i < G->g.n_ops; i++) {
        k3_op *op = &G->g.ops[i];
        int r = ((g_cpu_kinds >> op->kind) & 1) ? 0 : aocl_kern_prepare(G, i);
        G->ao[i].gpu = r;
        if (r) ngpu++;
        else {
            ncpu++;
            if (!strstr(miss, k3_kind_names[op->kind]) && strlen(miss) < 1900) {
                strcat(miss, k3_kind_names[op->kind]);
                strcat(miss, ",");
            }
        }
    }
    clFinish(aocl_q);
    G->nfallback = ncpu;
    printf("AOCL_PREPARE %s ops=%d gpu=%d cpu=%d%s%s prep_ms=%.0f\n", G->tag, G->g.n_ops, ngpu, ncpu, ncpu ? " cpu_kinds=" : "",
           miss, aocl_now_ms() - t0);
}

/* host access: coarse-grained SVM is mapped around every host read / write */
void *aocl_map(aocl_graph *G, int tid, int write)
{
    CK(clEnqueueSVMMap(aocl_q, CL_TRUE, write ? CL_MAP_READ | CL_MAP_WRITE : CL_MAP_READ, G->base[tid], G->bsize[tid], 0,
                       NULL, NULL), "SVMMap");
    return G->g.t[tid].data;
}
void aocl_unmap(aocl_graph *G, int tid) { CK(clEnqueueSVMUnmap(aocl_q, G->base[tid], 0, NULL, NULL), "SVMUnmap"); }

void aocl_set_input(aocl_graph *G, int i, const void *src)
{
    int id = G->g.inputs[i];
    aocl_svm_write(G->g.t[id].data, src, aocl_tbytes(G, id));
}
void aocl_get_output(aocl_graph *G, int i, void *dst)
{
    int id = G->g.outputs[i];
    aocl_svm_read(dst, G->g.t[id].data, aocl_tbytes(G, id));
}

/* one op on the CPU: map every allocation it touches, run the reference kernel, unmap */
static void run_cpu(aocl_graph *G, int idx)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    void *maps[K3_NIN + K3_NOUT + 2];
    int nm = 0;
    clFinish(aocl_q);
    void *bs[K3_NIN + K3_NOUT + 2];
    size_t sz[K3_NIN + K3_NOUT + 2];
    int nb = 0;
    for (int j = 0; j < op->nin + op->nout; j++) {
        int id = j < op->nin ? op->in[j] : op->out[j - op->nin];
        bs[nb] = G->base[id];
        sz[nb++] = G->bsize[id];
    }
    bs[nb] = G->wsvm;
    sz[nb++] = (size_t)g->wbytes + 64;
    for (int j = 0; j < nb; j++) {
        int seen = 0;
        for (int q = 0; q < nm; q++) seen |= maps[q] == bs[j];
        if (seen || !bs[j]) continue;
        CK(clEnqueueSVMMap(aocl_q, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, bs[j], sz[j], 0, NULL, NULL), "SVMMap");
        maps[nm++] = bs[j];
    }
    k3_ref_run(g, op);
    for (int q = 0; q < nm; q++) CK(clEnqueueSVMUnmap(aocl_q, maps[q], 0, NULL, NULL), "SVMUnmap");
}

static cl_event *g_ev;
static int g_nev, g_cap;

/* cl_qcom_recordable_queues (vendor extension; no header on the board): the whole graph's kernels are recorded once
 * on a recordable queue and replayed with one call (arguments never change: tensors live at fixed SVM addresses) */
typedef struct _cl_recording_qcom *cl_recording_qcom;
#define AOCL_QUEUE_RECORDABLE_QCOM (1u << 30)
typedef cl_recording_qcom (*new_rec_fn)(cl_command_queue, cl_int *);
typedef cl_int (*end_rec_fn)(cl_recording_qcom);
typedef cl_int (*enq_rec_fn)(cl_command_queue, cl_recording_qcom, size_t, const void *, size_t, const void *, size_t,
                             const void *, size_t, const void *, cl_uint, const cl_event *, cl_event *);
static new_rec_fn p_new_rec;
static end_rec_fn p_end_rec;
static enq_rec_fn p_enq_rec;
static cl_command_queue g_recq;
static int g_rec_mode = -1;
static void try_record(aocl_graph *G)
{
    G->rec_tried = 1;
    if (G->nfallback) return;
    if (!p_new_rec) {
        p_new_rec = (new_rec_fn)clGetExtensionFunctionAddressForPlatform(g_plat, "clNewRecordingQCOM");
        p_end_rec = (end_rec_fn)clGetExtensionFunctionAddressForPlatform(g_plat, "clEndRecordingQCOM");
        p_enq_rec = (enq_rec_fn)clGetExtensionFunctionAddressForPlatform(g_plat, "clEnqueueRecordingQCOM");
        if (!p_new_rec || !p_end_rec || !p_enq_rec) { printf("AOCL_REC unavailable (no entry points)\n"); g_rec_mode = 0; return; }
        cl_int e;
        cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, AOCL_QUEUE_RECORDABLE_QCOM, 0};
        g_recq = clCreateCommandQueueWithProperties(aocl_ctx, aocl_dev, qp, &e);
        if (e != CL_SUCCESS) { printf("AOCL_REC recordable queue: %d\n", e); g_rec_mode = 0; return; }
    }
    cl_int e;
    cl_recording_qcom r = p_new_rec(g_recq, &e);
    if (e != CL_SUCCESS) { printf("AOCL_REC clNewRecordingQCOM: %d\n", e); return; }
    int nk = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        aocl_op *o = &G->ao[i];
        if (o->gpu != 1) continue;
        for (int k = 0; k < o->nk; k++, nk++)
            if ((e = clEnqueueNDRangeKernel(g_recq, o->k[k], o->dims[k], NULL, o->gws[k], o->uselws[k] ? o->lws[k] : NULL, 0,
                                            NULL, NULL)) != CL_SUCCESS) {
                printf("AOCL_REC record op %d: %d\n", i, e);
                return;
            }
    }
    if ((e = p_end_rec(r)) != CL_SUCCESS) { printf("AOCL_REC clEndRecordingQCOM: %d\n", e); return; }
    G->rec = r;
    printf("AOCL_REC %s recorded %d kernels\n", G->tag, nk);
}

void aocl_enqueue_ops(aocl_graph *G, int i0, int i1)
{
    if (g_rec_mode < 0) g_rec_mode = getenv("AOCL_REC") ? atoi(getenv("AOCL_REC")) : 0;
    if (g_rec_mode && !aocl_prof && i0 == 0 && i1 == G->g.n_ops) {
        if (!G->rec_tried) try_record(G);
        if (G->rec) {
            cl_int e = p_enq_rec(aocl_q, (cl_recording_qcom)G->rec, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, NULL);
            if (e == CL_SUCCESS) return;
            printf("AOCL_REC clEnqueueRecordingQCOM: %d (falling back)\n", e);
            G->rec = NULL;
        }
    }
    static int flush_first = -1;
    if (flush_first < 0) flush_first = getenv("AOCL_FLUSH_FIRST") ? atoi(getenv("AOCL_FLUSH_FIRST")) : 0;
    int nenq = 0;
    for (int i = i0; i < i1; i++) {
        aocl_op *o = &G->ao[i];
        if (o->gpu == 2) continue;
        /* AOCL_FLUSH_FIRST=n: submit the first n kernels at once so the GPU starts while the host enqueues the rest */
        if (flush_first && nenq++ == flush_first) clFlush(aocl_q);
        if (!o->gpu) {
            double t0 = aocl_now_ms();
            run_cpu(G, i);
            if (aocl_prof) G->prof_ns[i] += (aocl_now_ms() - t0) * 1e6;
            continue;
        }
        for (int k = 0; k < o->nk; k++) {
            cl_event ev, *pe = aocl_prof ? &ev : NULL;
            cl_int e = clEnqueueNDRangeKernel(aocl_q, o->k[k], o->dims[k], NULL, o->gws[k], o->uselws[k] ? o->lws[k] : NULL,
                                              0, NULL, pe);
            if (e != CL_SUCCESS) {
                fprintf(stderr, "aocl: enqueue op %d (%s, %s) kernel %d: %d gws %zu %zu %zu lws %zu %zu %zu\n", i,
                        k3_kind_names[G->g.ops[i].kind], o->impl, k, e, o->gws[k][0], o->gws[k][1], o->gws[k][2],
                        o->lws[k][0], o->lws[k][1], o->lws[k][2]);
                exit(4);
            }
            if (pe) {
                clFinish(aocl_q);
                cl_ulong s, t;
                clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
                clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t, &t, NULL);
                G->prof_ns[i] += (double)(t - s);
                o->kns[k] += (double)(t - s);
                clReleaseEvent(ev);
            }
        }
    }
    (void)g_ev; (void)g_nev; (void)g_cap;
}

void aocl_finish(void) { clFinish(aocl_q); }

/* ---- graph completion and GPU warm-up (idle-opt pass A) ------------------------------------------------------
 * AOCL_WAIT: 0 (default) clFinish; 1 marker event, flush, spin on its status; 3 a one-fibre kernel after the graph
 * writes a sequence number into a persistently mapped host-visible buffer (CL_MEM_ALLOC_HOST_PTR), flush, host spins
 * on it (2 s timeout -> clFinish), as gmpc_rt.c wait mode 3. Every mode leaves the queue drained of graph work. */
static int g_wait = -1, g_seq;
static cl_kernel g_kflag;
static cl_mem g_flagbuf;
static volatile int *g_flag;
long aocl_flag_fallbacks;
int aocl_wait_mode(void)
{
    if (g_wait < 0) g_wait = getenv("AOCL_WAIT") ? atoi(getenv("AOCL_WAIT")) : 0;
    return g_wait;
}
void aocl_finish_graph(void)
{
    const int w = aocl_wait_mode();
    if (w == 3) {
        cl_int e;
        if (!g_kflag) {
            g_kflag = aocl_kernel("util", "uflag", "");
            g_flagbuf = clCreateBuffer(aocl_ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 64, NULL, &e);
            CK(e, "flag buffer");
            g_flag = (volatile int *)clEnqueueMapBuffer(aocl_q, g_flagbuf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, 64, 0, NULL,
                                                        NULL, &e);
            CK(e, "flag map");
            g_flag[0] = 0;
            CK(clSetKernelArg(g_kflag, 0, sizeof(cl_mem), &g_flagbuf), "flag arg");
        }
        const int sv = ++g_seq;
        aocl_arg_i(g_kflag, 1, sv);
        size_t g1 = 1;
        CK(clEnqueueNDRangeKernel(aocl_q, g_kflag, 1, NULL, &g1, &g1, 0, NULL, NULL), "flag kernel");
        clFlush(aocl_q);
        const double tl = aocl_now_ms() + 2000;
        while (g_flag[0] != sv)
            if (aocl_now_ms() > tl) { aocl_flag_fallbacks++; break; }
        clFinish(aocl_q);                       /* returns at once when the flag was seen (queue already empty) */
        return;
    }
    if (w == 1) {
        cl_event ev;
        CK(clEnqueueMarkerWithWaitList(aocl_q, 0, NULL, &ev), "marker");
        clFlush(aocl_q);
        cl_int st = CL_QUEUED;
        while (st != CL_COMPLETE && st >= 0) clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
        clReleaseEvent(ev);
        return;
    }
    clFinish(aocl_q);
}

/* GPU warm kernel on its own in-order queue (the walker's xw_gwarm.c primitive inside aocl): a spin of `us`
 * microseconds of one work-group, calibrated back to back at the first call */
static cl_command_queue g_wq;
static cl_kernel g_kwarm;
static cl_mem g_wbuf;
static double g_ipu;
static void warm_launch(int n)
{
    size_t g = 64;
    aocl_arg_i(g_kwarm, 1, n);
    CK(clEnqueueNDRangeKernel(g_wq, g_kwarm, 1, NULL, &g, &g, 0, NULL, NULL), "warm kernel");
}
void aocl_warm(double us, int blocking)
{
    cl_int e;
    if (!g_wq) {
        g_wq = clCreateCommandQueueWithProperties(aocl_ctx, aocl_dev, NULL, &e);
        CK(e, "warm queue");
        g_kwarm = aocl_kernel("util", "uspin", "");
        g_wbuf = clCreateBuffer(aocl_ctx, CL_MEM_READ_WRITE, 64, NULL, &e);
        CK(e, "warm buffer");
        CK(clSetKernelArg(g_kwarm, 0, sizeof(cl_mem), &g_wbuf), "warm arg");
        warm_launch(1 << 10);
        clFinish(g_wq);
        double best = 1e30;
        for (int r = 0; r < 5; r++) {
            const double a = aocl_now_ms();
            warm_launch(1 << 16);
            clFinish(g_wq);
            const double d = (aocl_now_ms() - a) * 1e3;
            if (d < best) best = d;
        }
        g_ipu = (double)(1 << 16) / (best > 1 ? best : 1);
        printf("AOCL_WARM init iters_per_us=%.1f\n", g_ipu);
    }
    int n = (int)(us * g_ipu);
    warm_launch(n < 1 ? 1 : n);
    if (blocking) clFinish(g_wq); else clFlush(g_wq);
}
