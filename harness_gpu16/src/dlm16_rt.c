/* dlm16_rt.c: OpenCL runtime of the student (see dlm16.h). Two implementations of the same arithmetic:
 *  - persistent (dlm16.cl): one launch per eps step / action range, two work-groups (one per half of the SP) synchronised
 *    by a bounded device spin barrier. Fast, but the driver does not guarantee that the two work-groups are co-resident;
 *    the kernel reports a barrier timeout in its output.
 *  - multi (dlm16m.cl): 58 multi-work-group kernels per step in one in-order queue (every call site its own cl_kernel with
 *    fixed arguments). No cross-work-group synchronisation: always correct, slower.
 * G16_IMPL=auto (default): persistent, and a call whose launch reported a timeout is recomputed with the multi chain (the
 * result is always the multi chain's or a complete persistent run's); persist: no fallback (timeouts are fatal); multi.
 * Env: G16_PERF (high / normal / low: cl_qcom_perf_hint), G16_PROF=1 (multi: events on every kernel, per-call-site table
 * at close), G16_WAIT=block (default: blocking read) / spin (flush + spin on the last event: -0.8 ms per step, -0.4..-1.5 ms
 * per action, one CPU busy) / hybrid (action ranges block until the second-to-last step is done, then spin: no gain measured), G16_HOIST=1 (opt-in: hoist the memory path across the steps
 * of an action: 17.9 vs 21.0 ms of kernel per action when the two work-groups are co-resident, but the hoisted launches
 * lose co-residency in ~60 % of actions (then the multi chain recomputes the action), measured 2026-12-01). */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dlm16.h"
#include "dlm16m_cl.h"           /* static const char dlm16m_cl_src[] (generated from dlm16m.cl) */
#include "dlm16_cl.h"            /* static const char dlm16_cl_src[] (generated from dlm16.cl, the persistent variant) */

#define MAXK 64
#define MAXS 16
#define D 256
#define MR 20
typedef struct { cl_kernel k; size_t g, l; char name[24]; } site;
struct dlm16_ctx {
    cl_platform_id p; cl_device_id d; cl_context c; cl_command_queue q; cl_program pr;
    cl_mem img, P, I, X0, X1, PARTM, PARTF, MEMIN, H, QKV, CQ, O, MKV, XS, OUT, WIN, SCH, TEMB;
    site mid[MAXK]; int nmid;               /* everything between the embedding and the head */
    site emb_eval, head_eval, xinit, emb_act[MAXS], head_act[MAXS];
    int steps, have_sched, init, prof, spin;
    cl_event e0, e1;
    double kms;
    double ptime[MAXK + 4]; long pcount;
    char defs[2048];
    /* persistent path */
    int impl;                           /* 0 multi, 1 persistent only, 2 auto (persistent + multi fallback) */
    int persist;                        /* persistent path usable (probe passed) */
    cl_program pp; cl_kernel pks, pka, pkg; cl_mem S, bar, PO; cl_event pev, pev0;
    int gen, xsync, dstep, mkv_valid, hoist, waitmode;
    cl_mem MT;
    float *temb_h; double *sch_h; int nt_h;
    float xwin[192], xhost[192], cond_h[360];
    long n_persist, n_fallback;
};
double dlm16_now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
#define CK(e, what) do { cl_int _e = (e); if (_e) { fprintf(stderr, "dlm16: %s: OpenCL error %d\n", what, _e); exit(3); } } while (0)

static cl_mem buf(dlm16_ctx *C, size_t bytes)
{
    cl_int e;
    cl_mem m = clCreateBuffer(C->c, CL_MEM_READ_WRITE, bytes, NULL, &e); CK(e, "buffer");
    int z = 0;
    CK(clEnqueueFillBuffer(C->q, m, &z, 4, 0, bytes, 0, NULL, NULL), "fill");
    return m;
}
static cl_kernel kern(dlm16_ctx *C, const char *n) { cl_int e; cl_kernel k = clCreateKernel(C->pr, n, &e); CK(e, n); return k; }
static cl_kernel kern2(dlm16_ctx *C, const char *n) { cl_int e; cl_kernel k = clCreateKernel(C->pp, n, &e); CK(e, n); return k; }
#define SA(k, i, v) CK(clSetKernelArg(k, i, sizeof(v), &(v)), "arg")
static cl_mem NUL;

/* one GEMM call site (k_gemm argument order) */
typedef struct { int x0, y0, N4, K, NRG, CGW, KS, NCB, NKC, m, am; cl_mem A; int lda, a_off; cl_mem x, pend; int npend, pb_off,
                 g_off, be_off; cl_mem xw; int npart, em, b_off; cl_mem outh; int ldo, o_off; cl_mem xres, part; } gemm_args;
static void add_gemm(dlm16_ctx *C, const char *name, gemm_args a)
{
    site *s = &C->mid[C->nmid++];
    cl_kernel k = s->k = kern(C, "k_gemm");
    int i = 0;
    SA(k, i++, C->img); SA(k, i++, a.x0); SA(k, i++, a.y0); SA(k, i++, a.N4); SA(k, i++, a.K); SA(k, i++, a.NRG); SA(k, i++, a.CGW);
    SA(k, i++, a.KS); SA(k, i++, a.NCB); SA(k, i++, a.NKC); SA(k, i++, a.m); SA(k, i++, a.am);
    SA(k, i++, a.A); SA(k, i++, a.lda); SA(k, i++, a.a_off); SA(k, i++, a.x); SA(k, i++, a.pend); SA(k, i++, a.npend);
    SA(k, i++, C->P); SA(k, i++, a.pb_off); SA(k, i++, a.g_off); SA(k, i++, a.be_off); SA(k, i++, a.xw); SA(k, i++, a.npart);
    SA(k, i++, a.em); SA(k, i++, a.b_off); SA(k, i++, a.outh); SA(k, i++, a.ldo); SA(k, i++, a.o_off); SA(k, i++, a.xres);
    SA(k, i++, a.part);
    s->l = (size_t)a.NRG * a.CGW * a.KS; s->g = s->l * a.NCB * a.NKC;
    snprintf(s->name, sizeof s->name, "%s", name);
}
static void add_attn(dlm16_ctx *C, const char *name, cl_mem q, int qoff, int qs, cl_mem k_, int koff, cl_mem v, int voff, int ks,
                     int nk, int moff)
{
    site *s = &C->mid[C->nmid++];
    cl_kernel k = s->k = kern(C, "k_attn");
    int i = 0;
    SA(k, i++, q); SA(k, i++, qoff); SA(k, i++, qs); SA(k, i++, k_); SA(k, i++, koff); SA(k, i++, v); SA(k, i++, voff);
    SA(k, i++, ks); SA(k, i++, nk); SA(k, i++, C->P); SA(k, i++, moff); SA(k, i++, C->O);
    s->l = 32; s->g = 8 * 32;
    snprintf(s->name, sizeof s->name, "%s", name);
}
static int defv(dlm16_ctx *C, const char *k)          /* value of -Dk=v in the weight file's defines */
{
    char pat[64]; snprintf(pat, sizeof pat, "-D%s=", k);
    const char *p = strstr(C->defs, pat);
    if (!p) { fprintf(stderr, "dlm16: weight file lacks %s\n", k); exit(2); }
    return atoi(p + strlen(pat));
}
static void set_embed(dlm16_ctx *C, site *s, cl_mem xb, int xoff, cl_mem tb, int toff, cl_mem cb, int coff)
{
    cl_kernel k = s->k = kern(C, "k_embed");
    int i = 0;
    SA(k, i++, C->P); SA(k, i++, xb); SA(k, i++, xoff); SA(k, i++, tb); SA(k, i++, toff); SA(k, i++, cb); SA(k, i++, coff);
    SA(k, i++, C->MEMIN); SA(k, i++, C->X0);
    s->l = 256; s->g = 36 * 256; strcpy(s->name, "embed");
}
static void set_head(dlm16_ctx *C, site *s, int glue, int step)
{
    cl_kernel k = s->k = kern(C, "k_head");
    int i = 0, np = 4, pb = defv(C, "P_LAYERS") + 5 * defv(C, "PL_STRIDE") + defv(C, "PL_F2B");
    cl_mem sch = C->SCH ? C->SCH : C->OUT, win = C->WIN ? C->WIN : C->OUT;
    SA(k, i++, C->P); SA(k, i++, C->X1); SA(k, i++, C->PARTF); SA(k, i++, np); SA(k, i++, pb); SA(k, i++, C->OUT);
    SA(k, i++, glue); SA(k, i++, C->XS); SA(k, i++, sch); SA(k, i++, step); SA(k, i++, win);
    s->l = 256; s->g = 256; strcpy(s->name, "head");
}

/* ---- persistent path ---- */
static int persist_launch(dlm16_ctx *C, cl_kernel k, int gbase_arg, float *o)     /* returns 1 if the launch timed out */
{
    CK(clSetKernelArg(k, gbase_arg, sizeof(int), &C->gen), "gbase");
    size_t g = 512, l = 256;
    if (C->pev) clReleaseEvent(C->pev);
    CK(clEnqueueNDRangeKernel(C->q, k, 1, NULL, &g, &l, 0, NULL, &C->pev), "persistent launch");
    if (C->spin) {
        clFlush(C->q);
        cl_int st = 1;
        while (st != CL_COMPLETE) clGetEventInfo(C->pev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    }
    CK(clEnqueueReadBuffer(C->q, C->PO, CL_TRUE, 0, 194 * 4, o, 0, NULL, NULL), "read");
    memcpy(&C->gen, o + 192, 4);
    cl_ulong s = 0, e = 0;
    clGetEventProfilingInfo(C->pev, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
    clGetEventProfilingInfo(C->pev, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
    C->kms = (e - s) * 1e-6;
    if (o[193] == 0) { C->n_persist++; return 0; }
    int z = 0;                                   /* clear the sticky timeout flag for the next launch */
    CK(clEnqueueFillBuffer(C->q, C->bar, &z, 4, 4, 4, 0, NULL, NULL), "clear flag");
    C->n_fallback++;
    if (C->impl == 1) { fprintf(stderr, "dlm16: device barrier timed out (G16_IMPL=persist)\n"); exit(4); }
    return 1;
}
static void persist_open(dlm16_ctx *C, const char *opts)
{
    cl_int e;
    const char *src = dlm16_cl_src;
    C->pp = clCreateProgramWithSource(C->c, 1, &src, NULL, &e); CK(e, "program");
    char o[4096];
    snprintf(o, sizeof o, "-cl-std=CL3.0 %s %s", C->defs, opts ? opts : "");
    if (clBuildProgram(C->pp, 1, &C->d, o, NULL, NULL)) { fprintf(stderr, "dlm16: persistent build failed\n"); return; }
    C->pks = kern2(C, "dlm_step"); C->pka = kern2(C, "dlm_action"); C->pkg = kern2(C, "k_glue");
    size_t wg = 0;
    clGetKernelWorkGroupInfo(C->pka, C->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
    if (wg < 256) return;
    clGetKernelWorkGroupInfo(C->pks, C->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
    if (wg < 256) return;
    C->S = buf(C, 512 << 10); C->bar = buf(C, 64); C->PO = buf(C, 256 * 4);
    int stop = 0, mode = 0;
    cl_mem *a[] = {&C->img, &C->P, &C->S, &C->I, &C->PO, &C->bar};
    for (int i = 0; i < 6; i++) SA(C->pks, i, *a[i]);
    SA(C->pks, 7, stop); SA(C->pks, 8, mode);
    { cl_mem z0 = NUL; int r0 = 0; SA(C->pks, 9, z0); SA(C->pks, 10, r0); }
    float o_[194];
    int bad = 0;
    for (int i = 0; i < 3; i++) { int g0 = C->gen; bad += persist_launch(C, C->pks, 6, o_); C->dstep = C->gen - g0; }   /* probe on zero inputs */
    C->persist = bad == 0;
    if (bad) printf("DLM16 persistent probe: %d of 3 launches timed out\n", bad);
    C->n_persist = C->n_fallback = 0;
}

dlm16_ctx *dlm16_open(const char *weights, const char *opts)
{
    FILE *f = fopen(weights, "rb");
    if (!f) { perror(weights); return NULL; }
    char magic[8]; unsigned hdr[4];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "DLM16W01", 8) || fread(hdr, 4, 4, f) != 4) { fprintf(stderr, "dlm16: bad weight file\n"); return NULL; }
    dlm16_ctx *C = calloc(1, sizeof *C);
    size_t isz = (size_t)hdr[0] * hdr[1] * 16, psz = (size_t)hdr[2] * 4;
    void *im = malloc(isz), *pm = malloc(psz);
    if (hdr[3] >= sizeof C->defs || fread(C->defs, 1, hdr[3], f) != hdr[3] || fread(im, 1, isz, f) != isz || fread(pm, 1, psz, f) != psz) {
        fprintf(stderr, "dlm16: short weight file\n"); return NULL; }
    fclose(f);
    cl_int e;
    CK(clGetPlatformIDs(1, &C->p, NULL), "platform");
    CK(clGetDeviceIDs(C->p, CL_DEVICE_TYPE_GPU, 1, &C->d, NULL), "device");
    cl_context_properties cp[5] = {CL_CONTEXT_PLATFORM, (cl_context_properties)C->p, 0, 0, 0};
    const char *ph = getenv("G16_PERF");
    if (ph && *ph) { cp[2] = 0x40C2; cp[3] = !strcmp(ph, "high") ? 0x40C3 : !strcmp(ph, "low") ? 0x40C5 : 0x40C4; }
    C->c = clCreateContext(cp, 1, &C->d, NULL, NULL, &e); CK(e, "context");
    C->prof = getenv("G16_PROF") && atoi(getenv("G16_PROF"));
    C->spin = getenv("G16_WAIT") && !strcmp(getenv("G16_WAIT"), "spin");
    C->waitmode = getenv("G16_WAIT") && !strcmp(getenv("G16_WAIT"), "hybrid");   /* default: blocking read */
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    C->q = clCreateCommandQueueWithProperties(C->c, C->d, qp, &e); CK(e, "queue");
    const char *src = dlm16m_cl_src;
    C->pr = clCreateProgramWithSource(C->c, 1, &src, NULL, &e); CK(e, "program");
    char o[4096];
    snprintf(o, sizeof o, "-cl-std=CL3.0 %s %s", C->defs, opts ? opts : "");
    if (clBuildProgram(C->pr, 1, &C->d, o, NULL, NULL)) {
        static char log[1 << 16];
        clGetProgramBuildInfo(C->pr, C->d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "dlm16: build failed (%s)\n%s\n", o, log);
        return NULL;
    }
    cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, hdr[0], hdr[1], 0, 0, 0, 0, 0, 0, {NULL}};
    C->img = clCreateImage(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, im, &e); CK(e, "image");
    C->P = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, psz, pm, &e); CK(e, "params");
    free(im); free(pm);
    C->I = buf(C, 808 * 4); C->X0 = buf(C, 16 * D * 4); C->X1 = buf(C, 16 * D * 4);
    C->PARTM = buf(C, 4 * MR * D * 4); C->PARTF = buf(C, 4 * MR * D * 4);
    C->MEMIN = buf(C, MR * D * 2); C->H = buf(C, MR * 1024 * 2); C->QKV = buf(C, 16 * 768 * 2); C->CQ = buf(C, 16 * D * 2);
    C->O = buf(C, 16 * D * 2); C->MKV = buf(C, 6 * 17 * 512 * 2); C->XS = buf(C, 192 * 4); C->OUT = buf(C, 256 * 4);
    const int PL = defv(C, "P_LAYERS"), PS = defv(C, "PL_STRIDE");
    #define PLO(l, nm) (PL + (l) * PS + defv(C, nm))
    /* memory path: enc1 (+Mish), enc2 (4 k-chunks -> partials), cross-attention k / v of each layer */
    add_gemm(C, "enc1", (gemm_args){.x0 = 0, .y0 = 3072, .N4 = 256, .K = 256, .NRG = 5, .CGW = 32, .KS = 1, .NCB = 8, .NKC = 1, .m = 17,
             .am = 0, .A = C->MEMIN, .lda = 256, .x = NUL, .pend = NUL, .xw = NUL, .em = 1, .b_off = defv(C, "P_ENC1B"),
             .outh = C->H, .ldo = 1024, .xres = NUL, .part = NUL});
    add_gemm(C, "enc2", (gemm_args){.x0 = 0, .y0 = 3200, .N4 = 64, .K = 1024, .NRG = 5, .CGW = 32, .KS = 1, .NCB = 2, .NKC = 4, .m = 17,
             .am = 0, .A = C->H, .lda = 1024, .x = NUL, .pend = NUL, .xw = NUL, .em = 4, .outh = NUL, .xres = NUL, .part = C->PARTM});
    for (int l = 0; l < 6; l++)
        add_gemm(C, "kv", (gemm_args){.x0 = 128, .y0 = 512 * l + 128, .N4 = 128, .K = 256, .NRG = 5, .CGW = 32, .KS = 1, .NCB = 4,
                 .NKC = 1, .m = 17, .am = 2, .A = NUL, .x = NUL, .pend = C->PARTM, .pb_off = defv(C, "P_ENC2B"), .xw = NUL, .npart = 4,
                 .em = 0, .b_off = PLO(l, "PL_KVB"), .outh = C->MKV, .ldo = 512, .o_off = l * 17 * 512, .xres = NUL, .part = NUL});
    for (int l = 0; l < 6; l++) {
        cl_mem xp = l ? (((l - 1) & 1) ? C->X1 : C->X0) : C->X0, xc = (l & 1) ? C->X1 : C->X0;
        add_gemm(C, "qkv", (gemm_args){.x0 = 0, .y0 = 512 * l, .N4 = 192, .K = 256, .NRG = 4, .CGW = 32, .KS = 1, .NCB = 6, .NKC = 1,
                 .m = 16, .am = 1, .A = NUL, .x = xp, .pend = C->PARTF, .npend = l ? 4 : 0, .pb_off = l ? PLO(l - 1, "PL_F2B") : 0,
                 .g_off = PLO(l, "PL_N1G"), .be_off = PLO(l, "PL_N1B"), .xw = l ? xc : NUL, .em = 0, .b_off = PLO(l, "PL_QKVB"),
                 .outh = C->QKV, .ldo = 768, .xres = NUL, .part = NUL});
        add_attn(C, "sattn", C->QKV, 0, 768, C->QKV, 256, C->QKV, 512, 768, 16, defv(C, "P_TMASK"));
        add_gemm(C, "sa_o", (gemm_args){.x0 = 192, .y0 = 512 * l, .N4 = 64, .K = 256, .NRG = 4, .CGW = 16, .KS = 2, .NCB = 4, .NKC = 1,
                 .m = 16, .am = 0, .A = C->O, .lda = 256, .x = NUL, .pend = NUL, .xw = NUL, .em = 3, .b_off = PLO(l, "PL_SAOB"),
                 .outh = NUL, .xres = xc, .part = NUL});
        add_gemm(C, "ca_q", (gemm_args){.x0 = 0, .y0 = 512 * l + 128, .N4 = 64, .K = 256, .NRG = 4, .CGW = 16, .KS = 2, .NCB = 4,
                 .NKC = 1, .m = 16, .am = 1, .A = NUL, .x = xc, .pend = NUL, .g_off = PLO(l, "PL_N2G"), .be_off = PLO(l, "PL_N2B"),
                 .xw = NUL, .em = 0, .b_off = PLO(l, "PL_CAQB"), .outh = C->CQ, .ldo = 256, .xres = NUL, .part = NUL});
        add_attn(C, "cattn", C->CQ, 0, 256, C->MKV, l * 17 * 512, C->MKV, l * 17 * 512 + 256, 512, 17, defv(C, "P_MMASK"));
        add_gemm(C, "ca_o", (gemm_args){.x0 = 64, .y0 = 512 * l + 128, .N4 = 64, .K = 256, .NRG = 4, .CGW = 16, .KS = 2, .NCB = 4,
                 .NKC = 1, .m = 16, .am = 0, .A = C->O, .lda = 256, .x = NUL, .pend = NUL, .xw = NUL, .em = 3,
                 .b_off = PLO(l, "PL_CAOB"), .outh = NUL, .xres = xc, .part = NUL});
        add_gemm(C, "ffn1", (gemm_args){.x0 = 0, .y0 = 512 * l + 256, .N4 = 256, .K = 256, .NRG = 4, .CGW = 32, .KS = 1, .NCB = 8,
                 .NKC = 1, .m = 16, .am = 1, .A = NUL, .x = xc, .pend = NUL, .g_off = PLO(l, "PL_N3G"), .be_off = PLO(l, "PL_N3B"),
                 .xw = NUL, .em = 2, .b_off = PLO(l, "PL_F1B"), .outh = C->H, .ldo = 1024, .xres = NUL, .part = NUL});
        add_gemm(C, "ffn2", (gemm_args){.x0 = 0, .y0 = 512 * l + 384, .N4 = 64, .K = 1024, .NRG = 4, .CGW = 32, .KS = 1, .NCB = 2,
                 .NKC = 4, .m = 16, .am = 0, .A = C->H, .lda = 1024, .x = NUL, .pend = NUL, .xw = NUL, .em = 4, .outh = NUL,
                 .xres = NUL, .part = C->PARTF});
    }
    set_embed(C, &C->emb_eval, C->I, 0, C->I, 192, C->I, 448);
    set_head(C, &C->head_eval, 0, 0);
    for (int i = 0; i < C->nmid; i++) {
        size_t wg = 0;
        clGetKernelWorkGroupInfo(C->mid[i].k, C->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
        if (wg < C->mid[i].l) { fprintf(stderr, "dlm16: %s needs work-group %zu > limit %zu\n", C->mid[i].name, C->mid[i].l, wg); return NULL; }
    }
    { size_t wg = 0; cl_ulong pm_ = 0;
      clGetKernelWorkGroupInfo(C->mid[0].k, C->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
      clGetKernelWorkGroupInfo(C->mid[0].k, C->d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm_, &pm_, NULL);
      printf("DLM16KINFO k_gemm wgmax=%zu priv=%llu kernels_per_step=%d opts=%s\n", wg, (unsigned long long)pm_, C->nmid + 2, opts ? opts : ""); }
    clFinish(C->q);
    const char *im_ = getenv("G16_IMPL");
    C->impl = !im_ || !strcmp(im_, "auto") ? 2 : !strcmp(im_, "persist") ? 1 : 0;
    if (C->impl) persist_open(C, opts);
    printf("DLM16 impl=%s persistent=%s\n", C->impl == 2 ? "auto" : C->impl == 1 ? "persist" : "multi", C->persist ? "on" : "off");
    return C;
}

void dlm16_close(dlm16_ctx *C)
{
    if (!C) return;
    clFinish(C->q);
    if (C->prof && C->pcount) {
        printf("DLM16PROF calls=%ld (per call, ms; event START..END summed per call site)\n", C->pcount);
        double tot = 0;
        for (int i = 0; i < C->nmid + 2; i++) tot += C->ptime[i];
        for (int i = 0; i < C->nmid + 2; i++) {
            const char *n = i == 0 ? "embed" : i == C->nmid + 1 ? "head" : C->mid[i - 1].name;
            printf("DLM16PROF site=%d %s ms=%.4f share=%.3f\n", i, n, C->ptime[i] / C->pcount, C->ptime[i] / tot);
        }
        printf("DLM16PROF kernels_sum_ms=%.4f\n", tot / C->pcount);
    }
    if (C->e0) clReleaseEvent(C->e0);
    if (C->e1) clReleaseEvent(C->e1);
    clReleaseProgram(C->pr); clReleaseCommandQueue(C->q); clReleaseContext(C->c);
    free(C);
}

/* enqueue embed + mid + head; events on the first and last (or on all with G16_PROF) */
static void run_chain(dlm16_ctx *C, site *emb, site *head)
{
    cl_event ev[MAXK + 2];
    int n = C->nmid + 2;
    for (int i = 0; i < n; i++) {
        site *s = i == 0 ? emb : i == n - 1 ? head : &C->mid[i - 1];
        int want = C->prof || i == 0 || i == n - 1;
        CK(clEnqueueNDRangeKernel(C->q, s->k, 1, NULL, &s->g, &s->l, 0, NULL, want ? &ev[i] : NULL), s->name);
    }
    if (C->e0) clReleaseEvent(C->e0);
    if (C->e1) clReleaseEvent(C->e1);
    C->e0 = ev[0]; C->e1 = ev[n - 1];
    if (C->prof) {
        clFinish(C->q);
        for (int i = 0; i < n; i++) {
            cl_ulong a = 0, b = 0;
            clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, sizeof a, &a, NULL);
            clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, sizeof b, &b, NULL);
            C->ptime[i] += (b - a) * 1e-6;
            if (i && i < n - 1) clReleaseEvent(ev[i]);
        }
        C->pcount++;
    }
}
static void wait_read(dlm16_ctx *C, float *dst, int n)
{
    if (C->spin) {
        clFlush(C->q);
        cl_int st = 1;
        while (st != CL_COMPLETE) clGetEventInfo(C->e1, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    }
    CK(clEnqueueReadBuffer(C->q, C->OUT, CL_TRUE, 0, n * 4, dst, 0, NULL, NULL), "read");
}
static void kms(dlm16_ctx *C, cl_event e0)
{
    cl_ulong s = 0, e = 0;
    clGetEventProfilingInfo(e0, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
    clGetEventProfilingInfo(C->e1, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
    C->kms = (e - s) * 1e-6;
}

void dlm16_step_enqueue(dlm16_ctx *C, const float *x, const float *temb, const float *cond)
{
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 0, 192 * 4, x, 0, NULL, NULL), "write x");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 192 * 4, 256 * 4, temb, 0, NULL, NULL), "write temb");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 448 * 4, 360 * 4, cond, 0, NULL, NULL), "write cond");
    run_chain(C, &C->emb_eval, &C->head_eval);
}
void dlm16_finish(dlm16_ctx *C) { clFinish(C->q); }

int dlm16_step(dlm16_ctx *C, const float *x, const float *temb, const float *cond, float *eps)
{
    if (C->persist) {
        float o[194];
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 0, 192 * 4, x, 0, NULL, NULL), "write x");
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 192 * 4, 256 * 4, temb, 0, NULL, NULL), "write temb");
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 448 * 4, 360 * 4, cond, 0, NULL, NULL), "write cond");
        int mode = 0;
        SA(C->pks, 8, mode);
        C->mkv_valid = 0;
        if (!persist_launch(C, C->pks, 6, o)) { memcpy(eps, o, 192 * 4); return 0; }
    }
    dlm16_step_enqueue(C, x, temb, cond);
    wait_read(C, eps, 192);
    kms(C, C->e0);
    return 0;
}

int dlm16_set_sched(dlm16_ctx *C, const double *sch, int steps, const float *temb, int nt)
{
    if (steps > MAXS) { fprintf(stderr, "dlm16: %d steps > %d\n", steps, MAXS); return -1; }
    cl_int e;
    float *s = malloc(steps * 6 * 4);
    for (int i = 0; i < steps * 6; i++) s[i] = (float)sch[i];
    C->SCH = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, steps * 6 * 4, s, &e); CK(e, "sched");
    C->TEMB = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)nt * 1024, (void *)temb, &e); CK(e, "temb");
    C->WIN = clCreateBuffer(C->c, CL_MEM_READ_ONLY, (360 + 192 + steps * 192) * 4, NULL, &e); CK(e, "win");
    C->steps = steps;
    for (int i = 0; i < steps; i++) {
        int t = (int)sch[i * 6];
        if (t < 0 || t >= nt) { fprintf(stderr, "dlm16: schedule t %d outside the temb table (%d)\n", t, nt); return -1; }
        set_embed(C, &C->emb_act[i], C->XS, 0, C->TEMB, t * 256, C->WIN, 0);
        set_head(C, &C->head_act[i], 1, i);
    }
    free(s);
    C->xinit.k = kern(C, "k_xinit");
    SA(C->xinit.k, 0, C->WIN); SA(C->xinit.k, 1, C->XS);
    C->xinit.g = 256; C->xinit.l = 256;
    if (C->persist) {
        cl_mem *a[] = {&C->img, &C->P, &C->S, &C->WIN, &C->SCH, &C->TEMB};
        for (int i = 0; i < 6; i++) SA(C->pka, i, *a[i]);
        SA(C->pka, 9, C->PO); SA(C->pka, 10, C->bar);
        SA(C->pkg, 0, C->I); SA(C->pkg, 1, C->PO); SA(C->pkg, 2, C->WIN); SA(C->pkg, 3, C->SCH); SA(C->pkg, 4, C->TEMB);
        SA(C->pkg, 6, steps); SA(C->pkg, 7, C->S);
        C->temb_h = malloc((size_t)nt * 1024); memcpy(C->temb_h, temb, (size_t)nt * 1024); C->nt_h = nt;
        C->sch_h = malloc(steps * 48); memcpy(C->sch_h, sch, steps * 48);
        /* memory hoisting: MT[s] = the memory row of temb[t_s] (k | v of all layers), computed by full steps on that temb
         * (rows are independent: the same arithmetic as in any window) */
        C->hoist = getenv("G16_HOIST") && atoi(getenv("G16_HOIST"));     /* opt-in: see the header */
        cl_mem mt = NUL;
        if (C->hoist) {
            C->MT = buf(C, (size_t)steps * 6 * 512 * 2);
            float in0[808] = {0}, o[194];
            for (int i = 0; i < steps && C->hoist; i++) {
                memcpy(in0 + 192, temb + (size_t)sch[i * 6] * 256, 1024);
                int ok = 0;
                for (int tries = 0; tries < 5 && !ok; tries++) {
                    CK(clEnqueueWriteBuffer(C->q, C->I, CL_TRUE, 0, 808 * 4, in0, 0, NULL, NULL), "write");
                    ok = !persist_launch(C, C->pks, 6, o);
                }
                if (!ok) { C->hoist = 0; break; }
                for (int l = 0; l < 6; l++)       /* S_MKV = 26624 floats (dlm16.cl), layer stride 17 * 512 halves */
                    CK(clEnqueueCopyBuffer(C->q, C->S, C->MT, 26624 * 4 + (size_t)l * 17 * 512 * 2, ((size_t)i * 6 + l) * 1024, 1024, 0, NULL, NULL), "copy");
            }
            clFinish(C->q);
            if (C->hoist) mt = C->MT;
        }
        SA(C->pkg, 8, NUL);                 /* k_glue no longer writes the memory row: dlm_step (mode 1) does */
        SA(C->pks, 9, mt);
        C->mkv_valid = 0;
        printf("DLM16 hoist=%d\n", C->hoist);
    }
    C->have_sched = 1;
    return 0;
}

void dlm16_action_begin(dlm16_ctx *C, const float *win)
{
    CK(clEnqueueWriteBuffer(C->q, C->WIN, CL_FALSE, 0, (360 + 192 + C->steps * 192) * 4, win, 0, NULL, NULL), "write win");
    memcpy(C->xwin, win + 360, 192 * 4); memcpy(C->cond_h, win, 360 * 4);
    C->mkv_valid = 0;
    C->init = 1;
}

int dlm16_action_run(dlm16_ctx *C, int s0, int s1, float *xout)
{
    if (!C->have_sched) { fprintf(stderr, "dlm16: action without schedule\n"); return -1; }
    if (C->persist) {
        float o[194];
        /* range start: x (window or the last range's), the step's temb row, the window's cond -> I */
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 0, 192 * 4, C->init ? C->xwin : C->xhost, 0, NULL, NULL), "x");
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 192 * 4, 1024, C->temb_h + (size_t)C->sch_h[s0 * 6] * 256, 0, NULL, NULL), "temb");
        CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 448 * 4, 360 * 4, C->cond_h, 0, NULL, NULL), "cond");
        size_t g = 512, l = 256, gg = 256;
        cl_event mid = NULL;
        for (int s = s0; s < s1; s++) {
            int mode = C->hoist && C->mkv_valid;     /* 1: the memory path is hoisted (this window's MKV is resident) */
            CK(clSetKernelArg(C->pks, 6, sizeof(int), &C->gen), "gbase");
            CK(clSetKernelArg(C->pks, 8, sizeof(int), &mode), "mode");
            CK(clSetKernelArg(C->pks, 10, sizeof(int), &s), "mtrow");
            CK(clEnqueueNDRangeKernel(C->q, C->pks, 1, NULL, &g, &l, 0, NULL, s == s0 ? &C->pev0 : NULL), "step");
            C->gen += mode ? C->dstep - 2 : C->dstep;      /* skip mode: one device barrier (2 arrivals) fewer */
            C->mkv_valid = 1;
            SA(C->pkg, 5, s);
            if (C->pev) clReleaseEvent(C->pev);
            CK(clEnqueueNDRangeKernel(C->q, C->pkg, 1, NULL, &gg, &gg, 0, NULL, &C->pev), "glue");
            if (s == s1 - 2) { mid = C->pev; clRetainEvent(mid); }
        }
        if (C->waitmode == 1 && mid) {           /* hybrid: sleep until the second-to-last step is done, then spin */
            clFlush(C->q);
            clWaitForEvents(1, &mid);
            cl_int st = 1;
            while (st != CL_COMPLETE) clGetEventInfo(C->pev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
        }
        if (mid) clReleaseEvent(mid);
        if (C->spin) {
            clFlush(C->q);
            cl_int st = 1;
            while (st != CL_COMPLETE) clGetEventInfo(C->pev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
        }
        CK(clEnqueueReadBuffer(C->q, C->PO, CL_TRUE, 0, 194 * 4, o, 0, NULL, NULL), "read");
        memcpy(&C->gen, o + 192, 4);
        { cl_ulong a = 0, b = 0;
          clGetEventProfilingInfo(C->pev0, CL_PROFILING_COMMAND_START, sizeof a, &a, NULL);
          clGetEventProfilingInfo(C->pev, CL_PROFILING_COMMAND_END, sizeof b, &b, NULL);
          C->kms = (b - a) * 1e-6; clReleaseEvent(C->pev0); C->pev0 = NULL; }
        int x0init = C->init;
        C->init = 0;
        if (o[193] == 0) {
            C->n_persist++;
            memcpy(xout, o, 192 * 4); memcpy(C->xhost, o, 192 * 4);
            return 0;
        }
        int z = 0;
        CK(clEnqueueFillBuffer(C->q, C->bar, &z, 4, 4, 4, 0, NULL, NULL), "clear flag");
        C->n_fallback++;
        if (C->impl == 1) { fprintf(stderr, "dlm16: device barrier timed out (G16_IMPL=persist)\n"); exit(4); }
        C->mkv_valid = 0;
        /* fallback: the multi chain from the range's start x */
        CK(clEnqueueWriteBuffer(C->q, C->XS, CL_FALSE, 0, 192 * 4, x0init ? C->xwin : C->xhost, 0, NULL, NULL), "write x");
    }
    cl_event e0 = NULL;
    if (C->init) CK(clEnqueueNDRangeKernel(C->q, C->xinit.k, 1, NULL, &C->xinit.g, &C->xinit.l, 0, NULL, &e0), "xinit");
    C->init = 0;
    for (int s = s0; s < s1; s++) {
        run_chain(C, &C->emb_act[s], &C->head_act[s]);
        if (!e0) { e0 = C->e0; clRetainEvent(e0); }
    }
    wait_read(C, xout, 192);
    memcpy(C->xhost, xout, 192 * 4);
    kms(C, e0);
    clReleaseEvent(e0);
    return 0;
}

int dlm16_action(dlm16_ctx *C, const float *win, float *xout)
{
    dlm16_action_begin(C, win);
    return dlm16_action_run(C, 0, C->steps, xout);
}
double dlm16_last_kernel_ms(dlm16_ctx *C) { return C->kms; }
int dlm16_gen(dlm16_ctx *C) { (void)C; return 0; }
void dlm16_set_stop(dlm16_ctx *C, int stop) { (void)C; (void)stop; }
int dlm16_max_spins(dlm16_ctx *C)
{
    int b[4] = {0};
    if (C->bar) CK(clEnqueueReadBuffer(C->q, C->bar, CL_TRUE, 0, 16, b, 0, NULL, NULL), "read bar");
    return b[2];
}
/* persistent path: launches that completed / fell back to the multi chain */
void dlm16_spin_stats(dlm16_ctx *C, int *timeouts, int *maxspins) { *timeouts = (int)C->n_fallback; *maxspins = (int)C->n_persist; }
void dlm16_last_event_ms(dlm16_ctx *C, double *q2s, double *s2st, double *run)
{
    cl_ulong q = 0, s = 0, st = 0, e = 0;
    clGetEventProfilingInfo(C->e0, CL_PROFILING_COMMAND_QUEUED, sizeof q, &q, NULL);
    clGetEventProfilingInfo(C->e0, CL_PROFILING_COMMAND_SUBMIT, sizeof s, &s, NULL);
    clGetEventProfilingInfo(C->e0, CL_PROFILING_COMMAND_START, sizeof st, &st, NULL);
    clGetEventProfilingInfo(C->e1, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
    *q2s = (s - q) * 1e-6; *s2st = (st - s) * 1e-6; *run = (e - st) * 1e-6;
}
double dlm16_step_variant(dlm16_ctx *C, int mode)
{
    float o[192];
    double a = dlm16_now_ms();
    run_chain(C, &C->emb_eval, &C->head_eval);
    if (mode == 1) {
        clFlush(C->q);
        cl_int st = 1;
        while (st != CL_COMPLETE) clGetEventInfo(C->e1, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    } else if (mode == 2) clFinish(C->q);
    CK(clEnqueueReadBuffer(C->q, C->OUT, CL_TRUE, 0, 192 * 4, o, 0, NULL, NULL), "read");
    double w = dlm16_now_ms() - a;
    kms(C, C->e0);
    return w;
}
